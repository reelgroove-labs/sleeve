#!/usr/bin/env python3
# CD copy of scan_facts_route.py (29 Nov 2026; owner's decision: CD completely separate). CD only; uses scan_cd_facts.py.
# Change: numbered CD names (booklet_01 ...) fall back on their shape (shape_part).
"""One part through the facts route: stitch, cut out by facts, set upright, apply the user's decision, give it a name.

Result per part: GOOD, or DOUBT with the reason and the choices. With DOUBT Sleeve does not
guess; the user chooses, and that choice is remembered per part (.sleeve-decisions.json in the folder with the
scans) and applied next time.

Usage (from studio_bridge.py):
  scan_facts_route.py --part sidea --discogs <link> --out <folder> --work <temporary folder> scan1 scan2 ...
[--decision '{"crop":"square","rotate":90}']
Writes one JSON line with the result to stdout."""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile
from dataclasses import dataclass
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


def remembered(folder, scans):
    """The remembered decision for exactly these scans. Fact: a decision was about what you saw; if a scan was
    replaced since (same name, other content), it no longer applies (0.5.29: a new scan silently got 'leave as is'
    from the old one)."""
    got = load_decisions(folder).get(key_for(scans), {})
    if got.get('files') != fingerprint(scans):
        return {}
    return got.get('decision', {})


def save_decision(folder, scans, part, decision):
    data = load_decisions(folder)
    data[key_for(scans)] = {'part': part, 'decision': decision, 'files': fingerprint(scans)}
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
    # also barcode and catalogue number of the release (GF CDX insert: only '7243 5811702 8' at the top right)
    codes = [i['value'] for i in r.get('identifiers', []) if i.get('type') == 'Barcode' and i.get('value')] + \
            [l['catno'] for l in r.get('labels', []) if l.get('catno') and l['catno'].lower() != 'none']
    return ([a['name'] for a in r.get('artists', [])] + [r.get('title', '')] +
            [t['title'] for t in r.get('tracklist', []) if t.get('title')] + [l['name'] for l in r.get('labels', [])] + codes)


_DICT = None


def word_orientation(lines):
    """Fact: real words (dictionary, 3+ letters) read in exactly one orientation; in the others text recognition gives
    meaningless characters (You And I: 'You' upright, 'AOA', 'x] tn' upside down). lines: {degrees: [text lines]}.
    Returns the orientation, or None if it is not unambiguous."""
    global _DICT
    if _DICT is None:
        try:
            _DICT = {w.strip().lower() for w in open('/usr/share/dict/words') if len(w.strip()) >= 3}
        except OSError:
            _DICT = set()
    hits = {ang: sum(1 for t in ts for w in re.findall(r'[A-Za-z]{3,}', t) if w.lower() in _DICT) for ang, ts in lines.items()}
    good = [ang for ang, n in hits.items() if n]
    return good[0] if len(good) == 1 else None


def digipak_margin_text(image, dpi):
    """Read small legal or production text from the retained inner artwork."""
    from scan_disc_baseline import fast_vision_rows

    word_orientation({})  # load the same dictionary as the other OCR checks
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if not _DICT:
        return None
    width = max(120, round(15*dpi/25.4))
    readings = {}
    for side in range(4):
        band = np.rot90(gray, side)[:width]
        for half_turn in (0, 180):
            scores = []
            lines = []
            for block in np.array_split(band, 2, axis=1):
                view = np.ascontiguousarray(np.rot90(block, 2) if half_turn else block)
                found = fast_vision_rows(view, timeout=4) or []
                phrases = [row.split('\t')[1] for row in found if row.count('\t') == 2]
                words = {word.lower() for line in phrases for word in re.findall(r'[a-zA-Z]{4,}', line)
                         if word.lower() in _DICT}
                scores.append(sum(len(word) for word in words))
                lines.extend(line for line in phrases if len(line) > 16)
            if min(scores) >= 13 and sum(scores) >= 36:
                turn = (half_turn-90*side) % 360
                score = sum(scores)
                if turn not in readings or score > readings[turn][0]:
                    readings[turn] = (score, lines)
    if not readings:
        return None
    order = sorted(readings, key=lambda turn: readings[turn][0], reverse=True)
    best = order[0]
    score, lines = readings[best]
    if len(order) > 1 and score < 2*readings[order[1]][0]:
        return None
    return best, lines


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


HOLE_CUT_MM = 16.0    # Fallback diameter for an unmeasured CD spindle wall (owner's shadow-cleanup setting).


def widen_hole(img, px_mm):
    """Widen the existing spindle mask around its own centre when the native wall was unmeasurable."""
    import scan_cd_facts as SF
    n = img.shape[0]
    if img.shape != (n, n, 4) or px_mm <= 0:
        return img
    k = int(10 * px_mm); c = n // 2
    ys, xs = np.nonzero(img[c - k:c + k, c - k:c + k, 3] < 128)
    if len(xs) < 100 * px_mm ** 2:                         # a spindle hole of 15 mm is 177 mm2
        return img
    cx, cy = c - k + xs.mean() + .5, c - k + ys.mean() + .5
    out = img.copy()
    np.minimum(out[:, :, 3], 255 - SF.soft_disc(n, HOLE_CUT_MM / 2 * px_mm, cx, cy), out=out[:, :, 3])
    out[out[:, :, 3] == 0, :3] = 255                       # transparent = no scan
    return out


def clear_ring(img, px_mm):
    """CD, choice 'without stacking ring': makes the clear plastic around the spindle hole transparent. Fact: right
    next to the hole every CD is unprinted, so that colour is the plastic. The print starts where the colour
    deviates from it lastingly (1 mm); the cut lies on the edge of the print itself. If print continues onto the
    clear plastic (Girl), or no edge can be measured, the image stays as it is: never remove print."""
    n = img.shape[0]; st = .05; k = int(25 * px_mm); c = n // 2
    if img.shape != (n, n, 4) or px_mm <= 0 or 2 * k > n:
        return img
    part = img[c - k:c + k, c - k:c + k]; o = k + (n / 2 - c)
    lab = cv2.GaussianBlur(cv2.cvtColor(part[:, :, :3].astype(np.float32) / 255, cv2.COLOR_BGR2LAB), (0, 0), .05 * px_mm)
    r = np.arange(HOLE_CUT_MM / 2 + .3, 23.5, st); th = np.radians(np.arange(0, 360, .5)); mm = lambda v: int(round(v / st))
    u = cv2.remap(lab, (o + np.outer(np.cos(th), r * px_mm)).astype(np.float32), (o + np.outer(np.sin(th), r * px_mm)).astype(np.float32), cv2.INTER_LINEAR)
    w = np.float32([1 / 6, 1, 1]); m = np.median(u, 0); ref = np.median(m[:mm(.6)], 0)                    # light and shadow count less than colour

    def plastic(a, ink):                                   # colour is closer to the plastic than to the ink, or is a gloss/shadow of the edge
        v = (ref - ink) * w
        return (((a - ink) * w * v).sum(-1) > .5 * (v * v).sum(-1)) | (np.abs(a - ink)[..., 0] > np.maximum(12, .5 * np.abs(ref - ink)[..., 0]))

    far = np.linalg.norm((m - ref) * w, axis=1) > 1.8
    start = next((i for i in range(len(r) - mm(2)) if far[i:i + mm(1)].all()), None)
    if start is None:
        return img
    off = np.nonzero(plastic(m[:start + mm(1.8)], np.median(m[start + mm(.8):start + mm(1.8)], 0)))[0]
    cut = float(r[off[-1]] + st)
    # the print is sometimes slightly off the centre of the disc: measure the edge per angle and fit a circle through
    # it
    su = cv2.blur(np.vstack([u[-8:], u, u[:8]]), (1, 9))[8:-8]; i = mm(cut - r[0]); j = np.nonzero(np.abs(r - cut) < 1.6)[0]
    on = plastic(su[:, j], np.median(su[:, i + mm(.8):i + mm(1.8)], 1)[:, None])                         # print colour per angle: a print of several colours
    edge = np.array([r[j[v[-1]]] + st if len(v) else np.nan for v in map(np.flatnonzero, on)])
    ok = np.isfinite(edge) & (edge < r[j[-1]] - .1); A = np.c_[np.ones(len(th)), np.cos(th), np.sin(th)]; sx = sy = 0.; fit = None
    for _ in range(12):
        if ok.sum() < .4 * len(th):
            break
        fit = np.linalg.lstsq(A[ok], edge[ok], rcond=None)[0]; res = np.abs(edge - A @ fit)
        ok = np.isfinite(edge) & (res < max(.12, 2 * np.median(res[ok])))
    if fit is not None and ok.mean() >= .5 and np.median(np.abs(edge[ok] - A[ok] @ fit)) < .12 and np.hypot(fit[1], fit[2]) < 1:
        cut, sx, sy = map(float, fit)
    yy, xx = np.mgrid[:2 * k, :2 * k]; d = np.hypot(xx + .5 - o - sx * px_mm, yy + .5 - o - sy * px_mm) / px_mm
    hit = ((d < cut) & (part[:, :, 3] > 0) & (lab[:, :, 0] < ref[0] - 25)).astype(np.uint8)
    cnt, lb, box, _ = cv2.connectedComponentsWithStats(hit)
    ext = [float(np.ptp(d[lb == q])) for q in range(1, cnt) if box[q, 4] > px_mm ** 2]
    if max(ext, default=0) >= 2.5:                         # a pressed ridge is narrow and runs around; print runs inwards
        return img
    out = img.copy(); a = out[c - k:c + k, c - k:c + k, 3]
    np.minimum(a, np.uint8(np.clip((d - cut) * px_mm + .5, 0, 1) * 255), out=a)
    out[out[:, :, 3] == 0, :3] = 255                       # transparent = no scan
    return out


def inset_vinyl(img, dpi, diameter_mm):
    """Apply a radial cut at native scale to the already-centred disc."""
    import scan_cd_facts as SF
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


def confirmed_card_reading(image):
    from scan_print_readback import card_turn
    return card_turn(image)


def face_orientation(img):
    """Orientation from faces (Apple Vision): a face is upright. Only if there is a large face (the subject, at least
    15% of the width or height), clearly recognised, tilted within 20 degrees of a quarter turn, and all large
    faces agree (GF booklet: only a face and a logo, no text). Returns the clockwise rotation (0/90/180/270) or
    None."""
    import scan_upright as R
    if R.CD_OCR_JOB and R.ocr_unavailable():
        return None
    im = img
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3:4] / 255.0; im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    k = 1200 / max(im.shape[:2]); sm = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'face.png'); cv2.imwrite(path, sm)
        try:
            out = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), path, '--faces'], capture_output=True, text=True, timeout=10 if R.CD_OCR_JOB else 60).stdout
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


def release_photos(discogs):
    """All Discogs photos of this release."""
    import scan_discogs as SD
    try:
        return SD.release_images(discogs)[1] or []
    except Exception:
        return []


def cd_version(v):
    """An official CD version from the master list (Discogs: 'CD' is in major_formats, not in format)."""
    majors = [m.lower() for m in v.get('major_formats') or []]
    return ('cd' in majors or 'cdr' in majors) and 'unofficial' not in (v.get('format') or '').lower()


def version_photos(discogs, limit=12):
    """All photos of other CD versions of the same album (Discogs master), for the orientation only. Versions can have
    different print; so only a clear match counts (orient_by_photos)."""
    import scan_discogs as SD
    r = release_data(discogs) or {}
    if not r.get('master_id'):
        return []
    try:
        versions = json.loads(SD.get(f"https://api.discogs.com/masters/{r['master_id']}/versions?per_page=100")).get('versions', [])
    except Exception:
        return []
    out, n = [], 0
    for v in versions:
        if n >= limit:
            break
        if v.get('id') == r.get('id') or not cd_version(v):
            continue
        photos = release_photos(f"https://www.discogs.com/release/{v['id']}")
        if photos:
            out += photos; n += 1
    return out


def orient_by_photos(img, photos, disc=False, *, allow_cd_hint=False):
    """Fact: Discogs photos show how the part stands. Matching points (SIFT, rotation invariant) between our image and
    every photo; the rotation of the best matching photo is the orientation. Sleeve: rounded to a quarter turn.
    Returns (degrees clockwise, number of points), or None. With allow_cd_hint,
    a disc match below 40 points is tentative and needs independent print evidence."""
    import scan_discogs as SD
    if not photos:
        return None
    found = SD.matches(_small_for_match(img), photos, with_coverage=True)
    return SD.matched_orientation(found, disc, allow_cd_hint=allow_cd_hint)


def vote_orientation(found, min_each=20, min_total=50):
    """Owner, 29 Nov: adds up the evidence of several Discogs photos for the quarter turn of a sleeve. found:
    [(points, photo, transform, coverage)]. At least two different photos with min_each points each on the same
    quarter turn, min_total together, and no photo with min_each points on another quarter turn. Returns degrees or
    None."""
    import scan_discogs as SD
    votes = [match for match in SD.orientation_matches(found) if match[0] >= min_each]
    # Voting can only make up for too few points. It must never revive a
    # rejected strong match or hide disagreement by rounding to 90 degrees.
    if len(votes) < 2 or votes[0][0] >= 40 or sum(row[0] for row in votes) < min_total:
        return None
    return SD.agreed_photo_angle(votes)


def _small_for_match(img):
    base = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        a_ = img[:, :, 3:4] / 255.0
        base = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
    k = 1200 / max(base.shape[:2])
    return cv2.resize(base, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else base


@dataclass(frozen=True)
class ConfirmedCDPhoto:
    angle: float
    points: int
    residual: float
    rows: int


def confirm_cd_photo_hint(img, discogs, angle, points):
    """Check release text and parallel printed lines close to the proposed turn."""
    from scan_cd_opencv import rotate_disc
    from scan_disc_baseline import checked_photo_print_angle, normal

    release = release_data(discogs) or {}
    headings = [release.get('title') or '']
    headings.extend(track.get('title') or '' for track in release.get('tracklist', []))
    known = {text for heading in headings if len(text := normal(heading)) >= 8}
    for label in release.get('labels', []):
        number = normal(label.get('catno') or '')
        if sum(char.isdigit() for char in number) >= 5:
            known.add(number)
    if not known:
        return None
    step('checking printed text near the direction suggested by the CD photo')
    # Match the precision of the regular photo orientation used for OCR.
    angle = round(angle, 1) % 360
    reading = checked_photo_print_angle(rotate_disc(img, angle), 0, known_lines=known)
    if reading is None:
        return None
    slope, rows = reading
    if abs(slope) <= .22:
        return ConfirmedCDPhoto(angle, points, abs(slope), rows)
    if abs(slope) <= 3:
        corrected = round(angle - slope, 2) % 360
        final = checked_photo_print_angle(rotate_disc(img, corrected), 0, known_lines=known)
        if final is not None and abs(final[0]) <= min(.22, abs(slope) * .5):
            return ConfirmedCDPhoto(corrected, points, abs(final[0]), final[1])
    return None


def discogs_orientation(img, discogs, disc=False, *, same_release_only=False, allow_cd_hint=False):
    """Orientation from the photos of this release; if those say nothing clear, from the photos of other CD versions
    of the same album (owner's idea, 29 Nov: GF CDX only has photos of 250 px). Returns (degrees, points, source),
    a ConfirmedCDPhoto when its print corroborates a tentative match, or None."""
    import scan_discogs as SD
    small = None

    def compare(photos):
        nonlocal small
        if not photos:
            return []
        if small is None:
            small = _small_for_match(img)
        return SD.orientation_matches(SD.matches(small, photos, with_coverage=True))

    release = compare(release_photos(discogs))
    same = SD.matched_orientation(release, disc, allow_cd_hint=allow_cd_hint)
    if same and same[1] >= 40:
        return same[0], same[1], 'this release'
    if release and release[0][0] >= 40:
        # Strong but conflicting evidence on this pressing rules out using
        # another pressing to choose the direction.
        return None
    versions = [] if same_release_only else compare(version_photos(discogs))
    got = SD.matched_orientation(versions, disc)
    if got:
        return got[0], got[1], 'other versions'
    if same:
        try:
            verified = confirm_cd_photo_hint(img, discogs, *same)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            print(f'CD photo hint could not be checked against the print: {error}', file=sys.stderr)
            verified = None
        if verified is not None:
            return verified
    if not disc and versions:
        q = vote_orientation(versions)
        if q is not None:
            return q, sum(row[0] for row in versions if row[0] >= 20), 'several photos of other versions agree'
    return None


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
    x, y, w, h = (facts.get('precise_mm') or facts.get('box_mm'))[:4]
    H, W = lid.shape; m = int(.3 * pm)
    x0, y0, x1, y1 = int(x * pm), int(y * pm), int((x + w) * pm), int((y + h) * pm)
    # fact (owner, 2 Dec, Dominique front): if the cut is less than 1 mm from the image edge on all four sides, no
    # sheet fits behind the part there; dark print in those strips is card (black outside the yellow frame)
    thin = max(x0, y0, W - x1, H - y1) < pm
    back = None if thin else backing_mask(L, lab, pm)      # a dark or coloured sheet behind the part is not print either
    if back is not None:
        lid |= back[0]
    bands = [lid[y0:y1, :max(0, x0 - 1)], lid[y0:y1, min(W, x1 + 1):], lid[:max(0, y0 - 1), x0:x1], lid[min(H, y1 + 1):, x0:x1]]
    for b in bands:
        if b.size and min(b.shape) >= m and (~b).mean() > .5:
            return True
    return False


GLASS_MIN_MM = 175          # short side larger than any CD part: the whole glass plate was scanned
GLASS_MARGIN_MM = 6         # lid that stays around the card (like a separate scan of the card)
CHROMA_PAPER = 8.0          # OpenCV Lab: coloured paper behind the card (as scan_cd_sheet.CHROMA_MIN); the lid has no colour


def facts_log(fe, part, crop):
    """For research only (env SLEEVE_FACTS_LOG = folder): what scan_cd_facts measured per part."""
    d = os.environ.get('SLEEVE_FACTS_LOG')
    if d and fe is not None and (fe.stdout or fe.stderr):
        with open(os.path.join(d, f'{part}.txt'), 'a') as fh:
            fh.write(f'=== {crop}\n' + (fe.stdout or '') + (fe.stderr or ''))
    return fe


def card_on_glass_px(rgba, dpi, ppm=5.4):
    """(x0, y0, x1, y1, long mm, short mm) of the card on a glass scan (full resolution), or None. ppm 5.4: like the
    thumbnail in sorting (1600 px over 297 mm); from 8 px/mm the size is stable to about 0.1 mm."""
    import scan_cd, numpy as np
    k = ppm / (dpi / 25.4)
    small = rgba.convert('RGB').resize((max(1, int(rgba.width * k)), max(1, int(rgba.height * k))))
    r = scan_cd.card_box_on_glass(cv2.cvtColor(np.array(small), cv2.COLOR_RGB2BGR), ppm)
    if not r:
        return None
    L, S, (x0, y0, x1, y1) = r[:3]
    return x0 / k, y0 / k, x1 / k, y1 / k, L, S


def maxi_front_encloses(sq, m, tol=2.0):
    """Fact: the flap edge encloses the square edge (within tol mm) and is at least 20 mm longer on one side."""
    if not m or len(m) < 4 or not sq or len(sq) < 4:
        return False
    sx, sy, sw, sh = sq[:4]; mx, my, mw, mh = m[:4]
    inside = mx <= sx + tol and my <= sy + tol and mx + mw >= sx + sw - tol and my + mh >= sy + sh - tol
    return inside and max(mw, mh) >= max(sw, sh) + 20


def colour_extent(raw, dpi, cut, fmt, part):
    """Fact: everything coloured belongs to the card; the card is never smaller than its coloured area. If the
    coloured area clearly (>= 2 mm) extends beyond the cut and itself fits a size of this packaging, the cut is a
    print border: cut on the coloured area. (Places To Go: yellow frame almost up to the image edge, orange area
    inside it.) White card on white lid: only the print is coloured and it lies inside the cut."""
    import scan_cd_facts as SF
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
    if back is not None and np.hypot(back[1][1], back[1][2]) >= CHROMA_PAPER:
        return None                                                 # fact: on coloured paper the paper is coloured too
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


STITCH_FILES = ('scan_stitch.py', 'scan_light_columns.py', 'scan_blend.py', 'scan_fields.py', 'scan_memory.py', 'scan_progress.py', 'scan_dpi.py', 'scan_edges.py', 'scan_cutout.py', 'scan_cd_facts.py', 'scan_line_source.py', 'scan_seam_probe.py', 'scan_paper_light.py')


def stitch_key(scans, halved, disc):
    """Key of a stitched image: the scans (name, size, time), the options and the stitching code."""
    import hashlib
    h = hashlib.sha1()
    for f in STITCH_FILES:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(open(p, 'rb').read())
    for s in sorted(scans):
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


def sticker_route(a, decision, *, round_print=None):
    """Sticker (own scan, the sticker on its plastic sleeve): cut out by facts (scan_sticker.py: frame and edge, or
    circle), straighten on the text (artist and title of the release, or other clearly readable text; a round
    sticker to the degree, like a label), save with transparent corners."""
    os.makedirs(a.work, exist_ok=True)
    crop = os.path.join(a.work, 'sticker_crop.png'); up = os.path.join(a.work, 'sticker_up.png')
    result = {'part': a.part, 'scans': a.scans, 'verdict': 'GOOD', 'why': [], 'choices': [], 'decision': decision}
    if len(a.scans) > 1:
        result['why'].append(f'a sticker is one scan; only {os.path.basename(a.scans[0])} was used')
    dpi = scan_resolution(a.scans[0], a.release_dpi) or 0.0
    step('finding the edge of the round print' if round_print is not None else 'finding the edge of the sticker')
    fitted = None
    if round_print is not None:
        from scan_cd_sheet import refine_sticker_edge
        from scan_round_print import round_print_backing_chroma, round_print_opening

        source, outline = round_print
        ppm = dpi / 25.4
        opening = round_print_opening(source, outline, ppm)
        fitted = refine_sticker_edge(source, *outline, ppm, opening=opening)
        if fitted is None:
            backing = round_print_backing_chroma(source, ppm)
            if backing is not None:
                fitted = refine_sticker_edge(source, *outline, ppm, opening=opening, backing_chroma=backing)
        if fitted is None:
            result.update(verdict='FAILED', why=['the edge of the round print could not be verified at scan resolution'])
            print(json.dumps(result, ensure_ascii=False))
            return
        if opening is not None:
            result['opening_mm'] = round(2 * opening[2] / ppm, 1)
    elif dpi and a.format.startswith('cd') and (a.local_photo or a.discogs):
        from scan_cd_sheet import crop_round_sticker

        # Register the clean cover to locate a sticker laid over the print.
        # The cover photo cannot establish the sticker's reading direction.
        local_cover = cv2.imread(a.local_photo, cv2.IMREAD_COLOR) if a.local_photo else None
        photos = [local_cover] if local_cover is not None else release_photos(a.discogs) if a.discogs else []
        if photos:
            try:
                fitted = crop_round_sticker(a.scans[0], photos[0], dpi)
            except ValueError as error:
                result.update(verdict='FAILED', why=[str(error)])
                print(json.dumps(result, ensure_ascii=False))
                return
    if fitted is not None:
        image, rim, radius_mm = fitted
        edge = 'round print' if round_print is not None else 'sticker'
        result.update(crop_backend=f'{edge} edge measured at scan resolution', edge_support=round(rim, 3))
        if 'opening_mm' in result:
            result['crop_backend'] += '; centre opening verified in the raw scan'
        cv2.imwrite(crop, image)
        st = {'verdict': 'GOOD', 'why': [], 'shape': 'circle',
              'rim_seen': round(rim, 2), 'size_mm': [round(2 * radius_mm, 1)] * 2}
    else:
        r = subprocess.run([PY, os.path.join(HERE, 'scan_sticker.py'), a.scans[0], '--out', crop] + (['--dpi', str(dpi)] if dpi else []), capture_output=True, text=True)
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
    if 'rim_seen_native' in st:
        result.update(crop_backend='sticker edge measured at scan resolution', edge_support=st['rim_seen_native'])
    img = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
    words_note = None
    try:
        words = release_words(a.discogs) if a.discogs else []
    except Exception as e:
        words, words_note = [], f'which way is up: the text of the release could not be fetched from Discogs ({e})'
    circle = st.get('shape') == 'circle'
    scheduled = None
    if (fitted is not None or 'rim_seen_native' in st) and round_print is None and decision.get('rotate') is None:
        from scan_cd_sheet import sticker_schedule_turn
        scheduled = sticker_schedule_turn(img)
    if decision.get('rotate') in ROTATE or decision.get('rotate') == 0:
        if decision['rotate']:
            img = cv2.rotate(img, ROTATE[decision['rotate']])
        result['applied'] = f'rotated {decision["rotate"]}'
    elif scheduled is not None:
        from scan_cd_opencv import rotate_disc

        turn, dated_lines = scheduled
        img = (cv2.rotate(img, ROTATE[turn]) if turn in ROTATE
               else rotate_disc(img, turn) if turn else img)
        result['upright'] = {'verdict': 'GOOD', 'rotate_clockwise': turn, 'read_upright': dated_lines}
        result['applied'] = 'upright from the parallel lines of printed dates'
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
        if upright.get('verdict') not in ('GOOD', 'READABLE') and not RT.CD_OCR_JOB and RT.accurate_is_slow():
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
        recovered = None
        if round_print is not None and upright.get('verdict') not in ('GOOD', 'READABLE'):
            from scan_print_readback import round_turn
            recovered = round_turn(img, upright.get('rotate_clockwise'))
        if recovered is not None:
            from scan_cd_opencv import rotate_disc
            angle, evidence = recovered
            img = rotate_disc(img, angle) if angle else img
            result['upright'] = dict(rotate_clockwise=angle, verdict='GOOD', read_upright=evidence)
            result['applied'] = 'upright from parallel printed rows confirmed after rotation'
        elif dark:
            if dark['rotate_clockwise'] in ROTATE:
                img = cv2.rotate(img, ROTATE[dark['rotate_clockwise']])
            result['applied'] = 'upright from ' + ('known text of the release' if dark['verdict'] == 'GOOD' else 'readable text') + ' (read in black and white)'
        elif upright.get('verdict') in ('GOOD', 'READABLE') and os.path.exists(up):
            turn = upright.get('rotate_clockwise')
            if fitted is not None and turn is not None:
                from scan_cd_opencv import rotate_disc

                turn %= 360
                if turn in ROTATE:
                    img = cv2.rotate(img, ROTATE[turn])
                elif turn:
                    img = rotate_disc(img, turn)
            else:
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
            name = N.release_name(a.discogs, a.part, a.variant, a.year)
        except Exception as e:
            result['name_note'] = str(e)
    result['namesApplied'] = bool(name and not a.target)
    name = name or f'{os.path.splitext(os.path.basename(a.scans[0]))[0]}_{a.part}'
    os.makedirs(a.out, exist_ok=True)
    occurrence = max(1, a.occurrence or 1)
    path = a.target or os.path.join(a.out, name + ('.png' if occurrence == 1 else f'_{occurrence}.png'))
    n = occurrence + 1
    while a.occurrence is None and not a.target and os.path.exists(path) and not a.decision:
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
            lab, facts = scan_label.extract(f, dpi)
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
            f = scan_label.label_boundary(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q)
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


def paste_label(raw, scan_path, dpi, others=(), expand_mm=None, label_data=None):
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
    if expand_mm:
        # Reuse the native material cut. A Hough print ring is not a paper mask.
        # Confirm a lasting material change independently of the print-circle finder.
        label_data = scan_label.extract(scan_path, dpi, material_only=True)
        label_pixels, label_facts = label_data
        if (label_pixels is None or not label_facts.get('source_bounds')
                or not label_facts.get('source_label_ellipse')
                or label_facts.get('edge_coverage', 0) < .8):
            return None, 'retouch not applied: native paper boundary was not measured'
    # label circle in the label scan and in the stitched image (at 1/4)
    with open_srgb(scan_path) as src_img:
        src = cv2.cvtColor(np.asarray(src_img), cv2.COLOR_RGB2BGR)
    # measure the label edge on the raw scan (the edge finder is sensitive: with the light correction it no longer
    # found the label in Together Alone clear 0013), then the same light correction as in stitching (otherwise the
    # stripes return)
    fs = scan_label.label_boundary(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q)
    for q2 in ((5, 3) if fs is None else ()):
        # The circle finder sometimes picks a wrong candidate at one scale (US white B, label scan 0015: nothing at
        # 1/4, the same edge at 1/5 and 1/3). Then use another scale, converted back to 1/4.
        f2 = scan_label.label_boundary(cv2.resize(src, None, fx=1/q2, fy=1/q2, interpolation=cv2.INTER_AREA), pm / q2)
        if f2 is not None:
            fs = (f2[0], f2[1] * q2 / q, f2[2] * q2 / q, f2[3] * q2 / q, f2[4])
            break
    if fs is None:
        fs = scan_label.closeup_label(cv2.resize(src, None, fx=1/q, fy=1/q, interpolation=cv2.INTER_AREA), pm / q)   # separate label scan
    if fs is not None:
        # The label lies around the centre hole. No hole in the centre of the circle that was found, or no LP label
        # size, but a hole elsewhere with a label edge around it: that is the label (Trails of Fails 2022 side B: the
        # circle was a round piece of photo between the branches)
        from scan_cd_facts import find_hole as _fh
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
    fr = scan_label.label_boundary(small, pm / q)
    for q2 in ((5, 3) if fr is None else ()):
        # same as for the label scan: at another scale the circle finder sometimes does find the edge (FBOW 2023 red)
        sm2 = cv2.resize(im[..., :3], None, fx=1/q2, fy=1/q2, interpolation=cv2.INTER_AREA)
        sm2[cv2.resize(im[..., 3], (sm2.shape[1], sm2.shape[0]), interpolation=cv2.INTER_NEAREST) == 0] = 255
        f2 = scan_label.label_boundary(sm2, pm / q2)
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
                    f2 = scan_label.label_boundary(sub, pm / q)
                    if f2 is not None:
                        fr = (f2[0], f2[1] + c0, f2[2] + c1, f2[3], f2[4])
                    else:
                        # Fact: the alignment places the label of the label scan on the stitched image; that is the
                        # spot (coarse; precise alignment and the edge follow below at true size)
                        fr = (0.0, float(gx), float(gy), float(fs[3]), 0.0)
    if fs is None or fr is None:
        return None, 'the label edge could not be found'
    sx, sy, sr = fs[1] * q, fs[2] * q, fs[3] * q
    if expand_mm:
        sx, sy, da_, db_, angle_ = label_facts['source_label_ellipse']
        sr = (da_ + db_) / 4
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
    original_label_piece = piece if expand_mm else None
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
    if expand_mm:
        cx, cy = A @ np.array([sx-a0, sy-b0, 1.])
        rr = sr * float(np.hypot(A[0, 0], A[1, 0]))
        yy, xx = np.ogrid[:y1-y0, :x1-x0]
        dist = np.hypot(xx-cx, yy-cy)
        scale = (rr + float(expand_mm) * pm) / rr
        transform = np.array([[scale, 0, cx*(1-scale)], [0, scale, cy*(1-scale)]], np.float64)
        enlarged_A = transform @ np.vstack([A, [0., 0., 1.]])
        w = cv2.warpAffine(original_label_piece, enlarged_A, (w.shape[1], w.shape[0]), flags=cv2.INTER_LANCZOS4)
        cover = cv2.warpAffine(np.ones(original_label_piece.shape[:2], np.uint8), enlarged_A, (w.shape[1], w.shape[0]), flags=cv2.INTER_NEAREST) > 0
        original_label_piece = None
        # The alpha belongs to extract()'s refined native material ellipse,
        # in its own crop coordinates. Transform it with the SAME source map.
        left_, top_ = label_facts['source_bounds'][:2]
        mask_A = enlarged_A.copy()
        mask_A[:, 2] += enlarged_A[:, :2] @ np.array([left_-a0, top_-b0])
        paper_alpha = cv2.warpAffine(label_pixels[..., 3].astype(np.float32)/255., mask_A,
                                    (w.shape[1], w.shape[0]), flags=cv2.INTER_LINEAR)
        e = e * scale
    al = (np.clip(e - .1 * pm - dist + .5, 0, 1) * cover * (crop[..., 3] > 0)).astype(np.float32)[..., None]
    if expand_mm:
        al = (paper_alpha * cover * (crop[..., 3] > 0) * (dist > 6*pm))[..., None]

    inner = (dist < .9 * rr) & cover & (crop[..., 3] == 255)
    gain = crop[..., :3][inner].astype(np.float64).mean(0) / np.maximum(w[inner].astype(np.float64).mean(0), 1)
    gain = np.clip(gain, .8, 1.25)
    crop[..., :3] = np.clip(w * gain * al + crop[..., :3] * (1 - al), 0, 255).astype(np.uint8)
    shadow_note = ''
    if not expand_mm and os.environ.get('SLEEVE_LIGHT_COLUMNS') and not os.environ.get('SLEEVE_LABEL_SHADOW_OFF'):   # off: for comparison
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
    im[y0:y1, x0:x1] = crop
    if not cv2.imwrite(raw, im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        return None, 'the merged image could not be saved'
    dev = (edge - rr) / pm
    cut_note = (f'cut at the label edge of the merged image ({dev.min():+.2f} to {dev.max():+.2f} mm from the circle'
                + (f', {int(weak.sum())} of {N} directions without a clear edge' if weak.any() else '') + ')')
    if expand_mm:
        cut_note = 'cut from the native source paper mask; inner printed rings not used'
        shadow_note += '; user retouch: paper label and printing enlarged 1 mm radially (2 mm diameter); centre hole preserved'
    return (f'{n} matching points, tone x{gain[2]:.3f}/{gain[1]:.3f}/{gain[0]:.3f} (R/G/B), ' + cut_note
            + shadow_note + (f'; {compose_note}' if compose_note else '')), None


def note_fast_reading(result):
    """Sleeve 0.5.60: if text (side, orientation, label) was read in fast mode only because the accurate macOS model
    did not work (28 Nov: 'ANECompilerService ... mkdir failed'), the result says so; orientation and side are less
    certain then."""
    import scan_upright as R_
    if getattr(R_, 'FAST_READS', 0):
        result['ocr_fast_only'] = True
        result['applied'] = (result.get('applied', '') + ' text read in fast mode only (accurate macOS text recognition unavailable)').strip()


def trim_disc(path, target_mm, dpi):
    """Sleeve 0.5.58: makes a cut-out record side (RGBA, centre of the image) smaller all around to target_mm: cut out
    the centre with the same soft circle edge as in cutting. Profile and dpi stay. Returns the new size in mm."""
    import scan_cd_facts as SF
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
    image, facts = scan_label.extract(source, dpi)
    result.update(facts)
    if image is None:
        print(json.dumps(result))
        return
    grow = getattr(a, 'label_enlarged_mm', 0.0) or 0.0
    if grow > 0 and facts.get('diameter_mm'):
        # Fact: a label has its own size (99-100 mm); enlarging it by 1 mm all around is a retouch of the side
        # (paste_label: the paper scaled around the centre of the label). A separate label from that side (no scan
        # shows the whole label: For Bitter Or Worse 2021 gold, 101.0 mm) gets that scale back, so it is the same size
        # as a label from a separate label scan.
        d = float(facts['diameter_mm']); k = (d - 2 * grow) / d
        image = cv2.resize(image, (max(1, round(image.shape[1] * k)), max(1, round(image.shape[0] * k))), interpolation=cv2.INTER_AREA)
        result['diameter_mm'] = round(d - 2 * grow, 2)
        result['applied'] = (result.get('applied', '') + f' label enlargement of the side undone ({d:.2f} -> {d - 2 * grow:.2f} mm): the label at its own size').strip()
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
        angle, scores, hits = scan_upright.disc_angle(raw, words, dpi / 25.4)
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


PHOTO_LEVEL_MAX_DEG = 18


def disc_text_tilt(rows, min_width=.12, min_agree=3, *, max_angle=60):
    """Fact: the straight text lines on a CD label (title, credits, ISRC) are horizontal. rows: [(text, angle in
    degrees with y up, width as part of the disc)]. Returns the shared angle, 0.0 if it is already straight, or
    None if there are too few lines or they disagree (edge text runs around and does not count)."""
    import statistics
    kept = [a for _, a, w in rows if w >= min_width and abs(a) <= max_angle]  # an unanchored scan can need a large turn
    if len(kept) < 3:
        return None
    m = statistics.median(kept)
    agree = [a for a in kept if abs(a - m) <= 1.5]
    if len(agree) < min_agree or len(agree) < .5 * len(kept):
        return None
    t = round(statistics.median(agree), 1)
    return 0.0 if abs(t) < .3 else t


def text_rows(img, corners=False, *, optional=False):
    """Text lines with their angle (degrees, y up) and width (part of the image), through sleeve_ocr --boxes. With
    corners also the corner points (part of the image, y up)."""
    import scan_upright as R
    with tempfile.TemporaryDirectory() as tmp:
        p_ = os.path.join(tmp, 'disc.png'); cv2.imwrite(p_, img)
        try:
            if R.CD_OCR_JOB:
                out = R.read_boxes(p_)
            else:
                out = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), p_, '--boxes'],
                                     capture_output=True, text=True, timeout=8 if optional else 60).stdout
        except subprocess.TimeoutExpired:
            if optional:
                return []
            out = R.read_after_preparing(p_) or ''
        except OSError:
            return []
    rows = []
    for line in out.splitlines():
        parts = line.split('\t')
        if len(parts) < 3:
            continue
        try:
            pts = [tuple(map(float, v.split(','))) for v in parts[2].split(';')]
            (x0, y0), (x1, y1) = pts[:2]
        except ValueError:
            continue
        row = (parts[1], math.degrees(math.atan2(y1 - y0, x1 - x0)), math.hypot(x1 - x0, y1 - y0))
        rows.append(row + (pts,) if corners else row)
    return rows


def line_slope(grey, box):
    """CD: slope (degrees, y up) of a printed text line, measured on the pixels. Along the right slope the tops and
    bottoms of the letters are sharpest. box: (x0, y0, x1, y1) in pixels. With an odd start angle, so exactly 0
    degrees (no interpolation, so sharper) gets no advantage."""
    x0, y0, x1, y1 = box
    xs = np.arange(x0, x1, 3, dtype=np.float32)
    reach = (y1 - y0) / 2 + .3 * min(y1 - y0, 60)
    ys = np.arange((y0 + y1) / 2 - reach, (y0 + y1) / 2 + reach, 1, dtype=np.float32)
    X = np.tile(xs, (len(ys), 1))
    best = (-1.0, 0.0)
    for a in np.arange(-1.2, 1.21, .02) + .007:
        Y = (ys[:, None] - math.tan(math.radians(a)) * (xs - (x0 + x1) / 2)[None, :]).astype(np.float32)
        rows = cv2.remap(grey, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32).mean(axis=1)
        best = max(best, (float((np.diff(rows) ** 2).sum()), float(a)))
    return best[1]


def remaining_tilt(slopes, limit=.3, spread=.15):
    """CD: text recognition measures a slope to about half a degree (Feet On The Ground UK stayed 0.4 degrees skewed).
    If at least three lines agree on the pixels about a skew of limit or more, use that; otherwise 0.0."""
    import statistics
    if len(slopes) < 3:
        return 0.0
    m = statistics.median(slopes)
    agree = [a for a in slopes if abs(a - m) <= spread]
    if abs(m) < limit or len(agree) < 3 or len(agree) < .6 * len(slopes):
        return 0.0
    return round(statistics.median(agree), 2)


def text_slopes(img, min_width=.18, max_width=.8):
    """CD: the slopes of the wide straight text lines on an (almost) level label, measured on the pixels."""
    n_h, n_w = img.shape[:2]
    grey = cv2.GaussianBlur(cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY), (0, 0), 2)
    out = []
    for _, angle, width, pts in text_rows(img, corners=True):
        if not min_width <= width <= max_width or abs(angle) > 4:
            continue
        xs, ys = [x * n_w for x, _ in pts], [(1 - y) * n_h for _, y in pts]
        out.append(line_slope(grey, (min(xs), min(ys), max(xs), max(ys))))
    return out


def rendered_cd_print_rows(gray):
    """Find separate printed baselines on a nearly upright label, away from the rim."""
    from scan_disc_baseline import fast_vision_rows

    height, width = gray.shape
    # Label art can hide smaller catalogue rows from OCR at full-disc scale.
    # Preserve the full-disc rows when reading a smaller section for more evidence.
    rows = []
    windows = ((0., 1., 0.), (.57, .96, .07), (.06, .44, .07))
    for top, bottom, margin in windows:
        inset = round(margin * width)
        first_y, last_y = round(top * height), round(bottom * height)
        preview = gray[first_y:last_y, inset:width - inset]
        scale = min(1.7, 1600 / max(preview.shape))
        preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for line in fast_vision_rows(preview, timeout=4) or ():
            fields = line.split('\t')
            if len(fields) != 3 or len(re.findall(r'[A-Za-z0-9]', fields[1])) < 6:
                continue
            try:
                xs, ys = zip(*(tuple(map(float, point.split(','))) for point in fields[2].split(';')))
            except ValueError:
                continue
            span = width - 2 * inset
            depth = last_y - first_y
            box = (round(inset + min(xs) * span), round(first_y + (1 - max(ys)) * depth),
                   round(inset + max(xs) * span), round(first_y + (1 - min(ys)) * depth))
            x0, y0, x1, y1 = box
            center_y = (y0 + y1) / (2 * height)
            breadth = (x1 - x0) / width
            if (not .072 <= breadth <= .83 or not .004 * height <= y1 - y0 <= .06 * height
                    or x1 - x0 < 3 * (y1 - y0)
                    or any(math.hypot(x / width - .5, center_y - .5) > .47 for x in (x0, x1))
                    or any(abs(center_y - row[0]) < .011 for row in rows)):
                continue
            slope = line_slope(gray, box)
            if abs(slope) < 1.17:
                rows.append((center_y, slope, breadth, box))
        yield rows


def refine_rendered_cd_print(image, render):
    """Apply a small turn only when independent rows agree and improve in the new render."""
    def luminance(disc):
        gray = cv2.cvtColor(disc[:, :, :3], cv2.COLOR_BGR2GRAY)
        if gray.dtype == np.uint16:
            gray = (gray >> 8).astype(np.uint8)
        return cv2.GaussianBlur(gray, (0, 0), 1.25)

    gray = luminance(image)
    for rows in rendered_cd_print_rows(gray):
        if len(rows) < 2:
            continue
        cluster = max(([row for row in rows if abs(row[1] - pivot[1]) <= .18]
                       for pivot in rows), key=lambda group: (len(group), sum(row[2] for row in group)))
        positions, angles, widths, boxes = zip(*cluster)
        wide = int(np.argmax(widths))
        wide_and_separated = len(cluster) >= 2 and max(widths) >= .25 and np.ptp(positions) >= .12
        compact_block = len(cluster) >= 5 and np.ptp(positions) >= .055
        if not (wide_and_separated or compact_block) or len(cluster) < .6 * len(rows):
            continue
        tilt = round(float(angles[wide] if wide_and_separated else np.median(angles)), 2)
        if not .25 <= abs(tilt) <= 1.05:
            continue
        candidate = render(tilt)
        if candidate is None:
            continue
        updated = luminance(candidate)
        dy, dx = ((new - old) / 2 for old, new in zip(gray.shape, updated.shape))
        residuals = [line_slope(updated, (round(x0 + dx), round(y0 + dy),
                                         round(x1 + dx), round(y1 + dy)))
                     for x0, y0, x1, y1 in boxes]
        residual = float(np.median(np.abs(residuals)))
        if (residual <= .16 and residual <= .45 * abs(tilt) and max(map(abs, residuals)) <= .28
                and (not wide_and_separated or abs(residuals[wide]) <= .12)):
            return candidate, tilt, residual, len(boxes)
    return None


def finish_legacy_disc_crop(image, facts, dpi, is_cd):
    margin = int(facts.get('turn_margin_px') or 0)
    if margin:
        image = np.ascontiguousarray(image[margin:-margin, margin:-margin])
        image[image[:, :, 3] == 0, :3] = 255
    if is_cd and facts.get('stack_ring') == 'kept':
        if not facts.get('hole_on_wall'):
            image = widen_hole(image, float(dpi) / 25.4)
        if os.environ.get('SLEEVE_CD_STACK_RING', 'keep') == 'remove':
            image = clear_ring(image, float(dpi) / 25.4)
    return image


def correct_photo_cd_track_angle(image, result, discogs, render):
    upright = result['upright']
    if not discogs or upright.get('verdict') != 'GOOD' or not any(
            line.startswith(('Discogs photo (', 'local reference photo ('))
            for line in (upright.get('read_upright') or [])):
        return None
    from scan_disc_text_recovery import refine_photo_track_angle

    turn = (upright.get('rotate_clockwise') or 0) + (upright.get('text_tilt_deg') or 0)
    step('checking printed track rows after aligning the disc with a photo')
    try:
        verified = refine_photo_track_angle(image, release_data(discogs) or {},
                                            lambda delta: render((turn + delta) % 360))
    except (OSError, ValueError, cv2.error) as error:
        print(f'Photo track check unavailable: {error}', file=sys.stderr)
        return None
    if verified is None:
        return None
    corrected, correction, residual = verified
    upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + correction, 2)
    upright['read_upright'] = [*upright['read_upright'], 'confirmed printed CD rows (gerichte trackregels)']
    result['verified_print_angle'] = {'basis': 'gerichte trackregels', 'residual_deg': round(residual, 3),
                                      'photo_correction_deg': round(correction, 3)}
    result['applied'] = (result.get('applied') or '') + f'; photo angle corrected on verified track rows ({correction:+.2f}°)'
    return corrected


def correct_cd_on_print(image, result, dpi, render, *, cardsleeve=False):
    """Check the rendered angle against several independent rows of print."""
    from scan_disc_baseline import checked_photo_print_angle

    direction = result['upright']
    evidence = direction.get('read_upright') or []
    photo = any(row.startswith(('Discogs photo (', 'local reference photo (')) for row in evidence)
    measured = any(row.startswith('level: parallel label text (') for row in evidence)
    if (direction.get('verdict') != 'GOOD' or result.get('verified_print_angle')
            or not (photo or measured) or (cardsleeve and not photo)):
        return None
    original_tilt = direction.get('text_tilt_deg') or 0
    current = (direction.get('rotate_clockwise') or 0) + original_tilt
    poses = [0.]
    if photo and not cardsleeve:
        frame = rect_tilt(image, dpi / 25.4)
        if .7 <= abs(original_tilt) <= 9:
            poses.append(-original_tilt)
        if frame is not None and .7 <= abs(frame) <= 9 and all(abs(frame-pose) > .4 for pose in poses):
            poses.append(frame)
    for pose in poses:
        reading = checked_photo_print_angle(image, pose)
        if reading is None:
            continue
        slope, rows = reading
        correction = round(pose - slope, 2)
        if abs(correction) < (.60 if cardsleeve else .48):
            return None
        if abs(correction) > (9 if photo and not cardsleeve else 2.5) or (cardsleeve and rows < 4):
            continue
        candidate = render((current + correction) % 360)
        if candidate is None or candidate.shape != image.shape:
            continue
        final = checked_photo_print_angle(candidate, 0)
        if (final is None or abs(final[0]) > min(.30, abs(correction)*.45)
                or (cardsleeve and final[1] < 4)):
            continue
        direction['text_tilt_deg'] = round(original_tilt + correction, 2)
        basis = 'separate printed rows after photo alignment' if photo else 'separate printed rows in the rendered CD'
        result['verified_print_angle'] = {'basis': basis,
                                          'rows': rows, 'correction_deg': correction,
                                          'residual_deg': round(abs(final[0]), 3)}
        result['applied'] += f'; angle confirmed from separate printed rows ({correction:+.2f}°)'
        return candidate
    return None


def dark_photo_baseline_tilt(image):
    """Refine a photo-derived turn using separated, parallel straight print edges."""
    if image.ndim != 3 or image.shape[2] != 4:
        return 0.
    size = 1050
    thumb = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb[:, :, :3], cv2.COLOR_BGR2GRAY)
    maximum = np.iinfo(image.dtype).max
    opaque = thumb[:, :, 3] >= .94 * maximum
    gray = gray.astype(np.float32) * (255 / maximum)
    if not np.any(opaque) or np.median(gray[opaque]) > 35:
        return 0.
    native = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) * (255 / maximum)
    stretched = np.clip((native - 9) * 17, 0, 255).astype(np.uint8)
    stretched[image[:, :, 3] < .94 * maximum] = 0
    stretched = cv2.resize(stretched, (size, size), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(cv2.GaussianBlur(stretched, (5, 5), 0), 35, 85)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 360, 35, minLineLength=33, maxLineGap=3)
    if segments is None:
        return 0.
    starts, ends = segments.reshape(-1, 2, 2).transpose(1, 0, 2)
    centers = (starts + ends) * .5
    vectors = ends - starts
    lengths = np.linalg.norm(vectors, axis=1)
    angles = (np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) + 90) % 180 - 90
    valid = (np.abs(angles) <= 4) & (np.linalg.norm(centers - size / 2, axis=1) < .42 * size)
    centers, lengths, angles = centers[valid], lengths[valid], angles[valid]
    groups = []
    for angle in angles:
        agree = np.abs(angles - angle) <= .55
        midpoints = centers[agree]
        extent = np.ptp(midpoints, axis=0)
        if len(midpoints) >= 3 and extent[1] >= .11 * size and lengths[agree].max() >= .075 * size:
            groups.append((float(lengths[agree].sum()), float(np.median(angles[agree]))))
    if not groups:
        return 0.
    weight, angle = max(groups)
    if abs(angle) < .35 or any(other_weight >= .70 * weight and abs(other - angle) > .75
                              for other_weight, other in groups):
        return 0.
    return round(-angle, 2)


def check_other_pressing_angle(candidate, dpi, words):
    """Check a photo's tilt against a printed frame and separated known lines."""
    from scan_cd_opencv import rotate_disc
    from scan_upright import found, norm
    known = {norm(word) for word in words if len(norm(word)) >= 5}
    if not known:
        return None, False
    flat = candidate[:, :, :3].copy()
    flat[candidate[:, :, 3] < .94 * np.iinfo(candidate.dtype).max] = 255
    tilt = rect_tilt(flat, dpi / 25.4)
    if tilt is None or not 3 <= abs(tilt) <= PHOTO_LEVEL_MAX_DEG:
        return None, False

    def confirmed_lines(image):
        grey = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2LAB)[:, :, 0]
        grey = cv2.createCLAHE(4, (16, 16)).apply(grey)
        grey[image[:, :, 3] < .94 * np.iinfo(image.dtype).max] = 255
        lines = []
        for text, angle, width, pts in text_rows(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), corners=True):
            token = norm(text)
            if (width < .10 or abs(angle) > 1 or len(token) < 6
                    or not any(found(word, token) or (token in word and len(token) >= .8 * len(word)) for word in known)):
                continue
            x, y = np.mean(pts, axis=0)
            if math.hypot(x - .5, y - .5) <= .42:
                lines.append((y, angle))
        return lines

    def enough_rows(lines):
        rows = []
        for y, _ in sorted(lines):
            if not rows or y - rows[-1] >= .015:
                rows.append(y)
        return bool(rows) and (rows[-1] - rows[0] >= .08
                               or len(rows) >= 3 and rows[-1] - rows[0] >= .04)

    after = []
    for offset in (0., -.3, .3):
        after.extend(confirmed_lines(rotate_disc(candidate, tilt + offset)))
        if enough_rows(after):
            break
    if not enough_rows(after) or enough_rows(confirmed_lines(candidate)):
        return None, True
    return tilt, False


def confirmed_disc_baseline_tilt(img, fine=False, contrast=False):
    """Check the baseline of straight OCR lines on the rendered label."""
    h, w = img.shape[:2]
    maximum = np.iinfo(img.dtype).max
    flat = np.rint(img[:, :, :3].astype(np.float32) * (255/maximum)).astype(np.uint8)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    if contrast:
        lightness = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)[:, :, 0]
        gray = cv2.createCLAHE(4, (16, 16)).apply(lightness)
        flat = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    opaque = img[:, :, 3] >= .94*maximum
    flat[~opaque] = 255
    gray[~opaque] = 255
    slopes = []
    fine_rows = []
    min_width, max_width = (.075, .86) if fine else (.08, .44)
    for text, angle, width, pts in text_rows(flat, corners=True, optional=fine):
        if len(re.sub(r'[^A-Za-z0-9]', '', text)) < 6 or not min_width <= width <= max_width or abs(angle) > 4:
            continue
        xs, ys = zip(*[(x*w, (1-y)*h) for x, y in pts])
        x0, x1 = max(0, int(min(xs))-2), min(w, int(max(xs))+2)
        y0, y1 = max(0, int(min(ys))-4), min(h, int(max(ys))+4)
        line = gray[y0:y1, x0:x1]
        if not .008*h <= line.shape[0] <= .05*h or line.shape[1] < 3*line.shape[0]:
            continue
        low, high = np.percentile(line, (12, 72))
        if high-low < (32 if contrast else 65):
            continue
        ink = (line < (low+high)*.5).astype(np.uint8)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(ink)
        x, y, cw, ch, area = boxes[1:].T
        glyph = (ch >= .28*line.shape[0]) & (cw < .27*line.shape[1]) & (area >= 12)
        if np.count_nonzero(glyph) < 6:
            continue
        points = np.column_stack((x[glyph]+cw[glyph]/2, y[glyph]+ch[glyph])).astype(np.float32)
        if np.ptp(points[:, 0]) < .65*line.shape[1]:
            continue
        vx, vy, px, py = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
        error = np.abs(points[:, 1] - (py + vy/vx*(points[:, 0]-px)))
        slope = -math.degrees(math.atan2(vy, vx))
        if fine:
            center_x, center_y = (x0 + x1) / (2*w), (y0 + y1) / (2*h)
            if np.median(error) <= .8 and math.hypot(center_x - .5, center_y - .5) <= .42:
                fine_rows.append((center_y, slope, width))
        elif np.median(error) <= 1.5:
            slopes.append(slope)
    if fine:
        # A small adjustment needs agreement across distinct rows of print.
        rows = []
        for y, slope, width in sorted(fine_rows):
            if not rows or y - rows[-1][0] >= .012:
                rows.append((y, slope, width))
        if contrast:
            return contrast_baseline_consensus(rows)
        if len(rows) < 3 or rows[-1][0] - rows[0][0] < .05:
            return 0.
        angles = np.array([slope for _, slope, _ in rows])
        center = np.median(angles)
        if .22 <= abs(center) <= .7 and np.all(np.abs(angles - center) <= .13):
            return round(float(center), 2)
        return 0.
    if len(slopes) < 2:
        return 0.
    middle = np.median(slopes)
    agree = [s for s in slopes if abs(s-middle) <= .35]
    if len(agree) < max(2, .60*len(slopes)) or not .35 <= abs(middle) <= 2.5:
        return 0.
    return round(float(np.median(agree)), 2)


def separated_print_tilt(img):
    """Check a logo-based turn against straight print on both sides of the hub."""
    small = cv2.resize(img, (900, 900), interpolation=cv2.INTER_AREA).astype(np.float32)
    small /= np.iinfo(img.dtype).max
    alpha = small[:, :, 3:4]
    gray = cv2.cvtColor(small[:, :, :3] * alpha + 1 - alpha, cv2.COLOR_BGR2GRAY)
    ink = np.maximum(cv2.GaussianBlur(gray, (0, 0), 3) - gray - .02, 0)

    def scores(angle):
        matrix = cv2.getRotationMatrix2D((450, 450), -angle, 1)
        turned = cv2.warpAffine(ink, matrix, (900, 900))
        bands = (turned[145:320, 240:660], turned[590:770, 240:660])
        return [float(np.var(np.diff(band.sum(axis=1)))) for band in bands]

    angles = np.linspace(-12, 12, 241)
    votes = np.array([scores(angle) for angle in angles])
    peaks = np.argmax(votes, axis=0)
    upper, lower = angles[peaks]
    if abs(upper - lower) > .3 or not 4 < abs(lower) < 11.5:
        return 0.
    # Require a distinct peak and decisive improvement over the original angle in each band.
    for band, peak in enumerate(peaks):
        alternatives = votes[np.abs(angles - angles[peak]) >= 1.5, band]
        if votes[peak, band] <= max(2 * votes[120, band], 1.35 * alternatives.max()):
            return 0.
    return round(float(lower), 2)


def contrast_baseline_consensus(rows):
    """Use a wide title confirmed elsewhere, or a majority of smaller print rows."""
    if len(rows) < 3:
        return 0.
    heights, slopes, widths = np.array(rows).T
    dominant = int(np.argmax(widths))
    slope = float(slopes[dominant])
    other = np.abs(heights - heights[dominant]) > .12
    agreed = other & (np.abs(slopes - slope) <= .075)
    if widths[dominant] >= .24 and .18 <= abs(slope) <= .7 and np.any(agreed):
        return round(float(np.median(np.r_[slope, slopes[agreed]])), 2)
    center = float(np.median(slopes))
    agree = np.abs(slopes - center) <= .17
    if len(rows) >= 5 and agree.sum() >= .75*len(rows) and np.ptp(heights[agree]) > .14:
        if .11 <= abs(center) <= .55:
            return round(center, 2)
    return 0.


def parallel_print_frames_tilt(image):
    """Measure two separated rectangular print frames with agreeing edges."""
    size = 1600
    maximum = np.iinfo(image.dtype).max
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = np.rint(gray.astype(np.float32) * (255/maximum)).astype(np.uint8)
    preview = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(image[:, :, 3], (size, size), interpolation=cv2.INTER_AREA)
    opaque = alpha >= .94*maximum
    dark_label = np.any(opaque) and np.median(preview[opaque]) <= 35
    gray = cv2.createCLAHE(5, (16, 16)).apply(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return 0.
    segments = lines.reshape(-1, 2, 2) / size
    delta = segments[:, 1] - segments[:, 0]
    centers = segments.mean(axis=1)
    length = np.linalg.norm(delta, axis=1)
    angle = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 90) % 180 - 90
    inner = np.linalg.norm(centers - .5, axis=1) < .44
    horizontal = np.flatnonzero(inner & (np.abs(angle) < .85) & (length >= .067))
    vertical = inner & (np.abs(angle) > 89) & (length >= .011)
    ys = np.sort(segments[vertical, :, 1], axis=1)
    vx = centers[vertical, 0]
    frames = []
    for pos, i in enumerate(horizontal):
        left_right = np.sort(segments[i, :, 0])
        for j in horizontal[pos + 1:]:
            top_bottom = np.sort(centers[[i, j], 1])
            gap = np.ptp(top_bottom)
            ends = np.sort(segments[j, :, 0])
            if (not .012 <= gap <= .085 or np.max(np.abs(left_right - ends)) > .019
                    or abs(angle[i] - angle[j]) > .13):
                continue
            sides = (np.max(np.abs(ys - top_bottom), axis=1) < .02) & (np.ptp(ys, axis=1) >= .65*gap)
            if all(np.any(sides & (np.abs(vx - x) < .015)) for x in (left_right + ends)/2):
                frames.append((float(top_bottom.mean()), float(np.mean(angle[[i, j]]))))
    if len(frames) >= 2:
        positions, angles = np.array(frames).T
        middle = np.median(angles)
        if np.ptp(positions) >= .045 and .25 <= abs(middle) <= .7 and np.ptp(angles) <= .16:
            return round(-float(middle), 2)
    if dark_label:
        return shadow_print_edges_tilt(centers, length, angle, horizontal, inner)
    return 0.


def shadow_print_edges_tilt(centers, length, angle, long_edges, inner):
    """Confirm long parallel edges against printing in a separate area."""
    candidates = []
    for pos, i in enumerate(long_edges):
        for j in long_edges[pos + 1:]:
            base = centers[[i, j]].mean(axis=0)
            dx, dy = np.abs(centers[i] - centers[j])
            tilt = float(np.mean(angle[[i, j]]))
            if dx > .025 or not .012 <= dy <= .060 or abs(angle[i] - angle[j]) > .12:
                continue
            other = (inner & (length >= .024) & (np.abs(centers[:, 1] - base[1]) >= .12)
                     & (np.abs(angle - tilt) <= .18))
            if np.count_nonzero(other) < 3 or np.ptp(centers[other, 1]) < .060:
                continue
            candidates.append((tilt + float(np.median(angle[other]))) / 2)
    if not candidates or np.ptp(candidates) > .16:
        return 0.
    tilt = float(np.median(candidates))
    return round(-tilt, 2) if .15 <= abs(tilt) <= .7 else 0.


def chromatic_frame_edges(channel):
    """Find shallow print edges in overlapping native-resolution tiles."""
    h, w = channel.shape
    scale = np.array([w, h])
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    contrast = cv2.createCLAHE(5, (8, 8))
    edges = []
    for y in np.arange(.06, .89, .053):
        for x in np.arange(.06, .89, .053):
            if math.hypot(x + .1 - .5, y + .1 - .5) > .49:
                continue
            x0, y0 = int(x*w), int(y*h)
            tile = channel[y0:int((y + .13)*h), x0:int((x + .12)*w)]
            lines = detector.detect(contrast.apply(cv2.GaussianBlur(tile, (7, 7), 0)))[0]
            if lines is None:
                continue
            for points in (lines.reshape(-1, 2, 2) + [x0, y0]) / scale:
                delta = points[1] - points[0]
                dx = abs(delta[0])
                if dx < .026:
                    continue
                tilt = math.degrees(math.atan(delta[1]/delta[0]))
                cx, cy = points.mean(axis=0)
                if abs(tilt) > .9 or math.hypot(cx - .5, cy - .5) > .44:
                    continue
                if any(abs(u-cx) < .006 and abs(v-cy) < .0009 and abs(s-dx) < .012
                       for u, v, s, _ in edges):
                    continue
                edges.append((cx, cy, dx, tilt))
    return edges


def metallic_frame_tilt(image):
    """Confirm shallow, parallel colour edges on the corresponding lightness edges."""
    scale = 255 / np.iinfo(image.dtype).max
    colors = np.rint(image[:, :, :3].astype(np.float32) * scale).astype(np.uint8)
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB)
    light, chroma = (chromatic_frame_edges(lab[:, :, channel]) for channel in (0, 1))
    candidates = []
    for i, (x, y, width, tilt) in enumerate(chroma):
        for xx, yy, wide, other in chroma[i + 1:]:
            middle = (tilt + other) / 2
            if (abs(x - xx) > .009 or abs(width - wide) > .018
                    or not .011 < abs(y - yy) < .05 or abs(tilt - other) > .16):
                continue
            supporting = [[edge for edge in light if abs(edge[0] - x) < .035
                           and abs(edge[1] - row) < .002 and edge[2] > .035
                           and abs(edge[3] - middle) < .32] for row in (y, yy)]
            if all(supporting):
                candidates.append((middle, max(supporting[0] + supporting[1], key=lambda edge: edge[2])))
    if not candidates or np.ptp([tilt for tilt, _ in candidates]) > .18:
        return 0.
    center, strongest = max(candidates, key=lambda candidate: candidate[1][2])
    tilt = precise_frame_edge(lab[:, :, 0], strongest)
    if tilt is not None and abs(tilt - center) <= .25:
        center = tilt
    return round(-center, 2) if .12 <= abs(center) <= .55 else 0.


def precise_frame_edge(channel, edge):
    """Fit the lightness gradient at fractional pixel positions along an edge."""
    x, y, length, tilt = edge
    h, w = channel.shape
    columns = np.arange(round((x - .44*length)*w), round((x + .44*length)*w))
    if columns.size < 30:
        return None
    predicted = np.rint(y*h + (columns - x*w)*math.tan(math.radians(tilt))).astype(int)
    gradient = np.abs(cv2.Sobel(cv2.GaussianBlur(channel, (7, 7), 0), cv2.CV_32F, 0, 1))
    offsets = np.arange(-3, 4)[:, None]
    peaks = predicted + np.argmax(gradient[predicted + offsets, columns], axis=0) - 3
    a, b, c = gradient[peaks - 1, columns], gradient[peaks, columns], gradient[peaks + 1, columns]
    good = (b > a) & (b > c)
    if np.count_nonzero(good) < .70*columns.size:
        return None
    subpixel = peaks[good] + .5*(a[good] - c[good]) / (a[good] - 2*b[good] + c[good])
    points = np.column_stack((columns[good], subpixel)).astype(np.float32)
    vx, vy, px, py = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
    if np.median(np.abs(subpixel - (py + vy/vx*(points[:, 0] - px)))) > .25:
        return None
    return math.degrees(math.atan2(vy, vx))


def enhanced_text_rows(img):
    """Text lines on contrast-enhanced channels (metallic/copper print that Vision does not read otherwise, GF cd)."""
    lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB)
    for ch in (cv2.normalize(lab[:, :, 1], None, 0, 255, cv2.NORM_MINMAX),
               cv2.createCLAHE(4.0, (16, 16)).apply(lab[:, :, 0])):
        rows = text_rows(cv2.cvtColor(ch, cv2.COLOR_GRAY2BGR))
        if disc_text_tilt(rows, min_width=.04, min_agree=4) is not None:
            return rows
    return []


def rect_tilt(img, px_mm):
    """Fact: a small printed frame (a logo such as dino music, a barcode) is straight on the disc; its edges run
    horizontally/vertically. Returns the skew in degrees (y up, like the text lines), or None if there is no clear
    rectangle. Only rectangles of 3-45 mm with four straight sides count."""
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB)
    angles = []
    for ch in (g, cv2.normalize(lab[:, :, 1], None, 0, 255, cv2.NORM_MINMAX)):
        e = cv2.Canny(cv2.GaussianBlur(ch, (5, 5), 0), 30, 90)
        e = cv2.dilate(e, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(ap) != 4 or not cv2.isContourConvex(ap):
                continue
            (cx_, cy_), (w_, h_), _ = cv2.minAreaRect(ap)
            if not (3 * px_mm <= min(w_, h_) and max(w_, h_) <= 45 * px_mm):
                continue
            if cv2.contourArea(ap) < .85 * w_ * h_:
                continue
            pts = ap.reshape(4, 2).astype(float)
            sides = [pts[(k + 1) % 4] - pts[k] for k in range(4)]
            v = max(sides, key=lambda q: math.hypot(*q))
            a_ = math.degrees(math.atan2(v[1], v[0]))
            a_ = (a_ + 45) % 90 - 45                         # up to a quarter turn
            angles.append(-a_)                               # image (y down) -> y up
    if not angles:
        return None
    import statistics
    m = statistics.median(angles)
    agree = [a_ for a_ in angles if abs(a_ - m) <= 1.5]
    if len(agree) < .6 * len(angles):
        return None
    t = round(statistics.median(agree), 1)
    return 0.0 if abs(t) < .3 else t


def marked_frame_tilt(img):
    """Taken over from Codex (codex-20261202; owner, 2 Dec: GF CDX cd). Last fallback if the text was read but could
    not be levelled: two equal round printed dots at the same radius give the horizontal axis, only if parallel
    edges in the print confirm that angle. Otherwise None."""
    size = 1200
    grey = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    soft = cv2.GaussianBlur(grey, (0, 0), 1)
    background = cv2.GaussianBlur(grey, (0, 0), 11)
    mask = (cv2.subtract(background, soft) > 8).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centre = np.full(2, size / 2)
    dots = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        point = np.array([x + w / 2, y + h / 2])
        if (9 <= min(w, h) <= max(w, h) <= 22 and .8 < w / h < 1.25
                and .6 < cv2.contourArea(contour) / (w * h) < .87
                and .41 * size < np.linalg.norm(point - centre) < .48 * size):
            dots.append((point, w * h))
    if len(dots) != 2:
        return None
    (left, area_left), (right, area_right) = sorted(dots, key=lambda dot: dot[0][0])
    midpoint = (left + right) / 2
    delta = right - left
    span = np.linalg.norm(delta)
    if (span < .65 * size or min(area_left, area_right) < .7 * max(area_left, area_right)
            or abs(np.linalg.norm(left - centre) - np.linalg.norm(right - centre)) > .012 * size):
        return None
    angle = math.degrees(math.atan2(delta[1], delta[0]))
    if abs(angle) > 45:
        return None
    axis = delta / span
    normal = np.array([-axis[1], axis[0]])
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
        cv2.normalize(soft, None, 0, 255, cv2.NORM_MINMAX))[0]
    if lines is None:
        return None
    edges = []
    for segment in lines.reshape(-1, 2, 2):
        direction = segment[1] - segment[0]
        length = np.linalg.norm(direction)
        line_angle = (math.degrees(math.atan2(direction[1], direction[0])) + 90) % 180 - 90
        along = np.sort((segment - midpoint) @ axis)
        across = float((segment.mean(axis=0) - midpoint) @ normal)
        if (.013 * size <= length <= .13 * size and abs(line_angle - angle) <= 2
                and abs(along.mean()) < .18 * size and abs(across) < .19 * size
                and np.linalg.norm(segment.mean(axis=0) - centre) < .43 * size):
            edges.append((*along, across))
    for i, (start, end, height) in enumerate(edges):
        for other_start, other_end, other_height in edges[i + 1:]:
            if (.009 * size <= abs(height - other_height) <= .035 * size
                    and min(end, other_end) - max(start, other_start) >= .008 * size):
                return 0.0 if abs(angle) < .3 else round(-angle, 1)
    return None


def title_lines(hits):
    """Number of lines (artist/title) the reading direction of the title rests on: 'direction from the title (2
    lines)' -> 2."""
    for h in hits or []:
        m = re.match(r'direction from the title \((\d+) lines?\)', h)
        if m:
            return int(m.group(1))
    return 0


LEVEL_ONLY_DOUBTS = ('no track rows could be levelled', 'set straight on the title only')


def levelling_allowed(upright, why):
    """Levelling on text lines/frame is allowed if the orientation is certain, or if the doubt was only about the
    levelling (orientation was read)."""
    return (upright or {}).get('verdict') == 'GOOD' or any(k in w for w in why for k in LEVEL_ONLY_DOUBTS)


def initial_disc_text_tilt(image, upright, max_angle):
    """Keep the converged angle of three or more independent printed rows."""
    if upright.get('verdict') == 'GOOD' and any(
            line.startswith('level: parallel label text (') for line in upright.get('read_upright') or ()):
        # A fresh OCR pass can agree on tangents of the curved rim text.
        # Keep the pixel-based orientation and leave fine levelling to the
        # baseline measurement on the rendered result.
        return 0.0
    return disc_text_tilt(text_rows(image), max_angle=max_angle)


def separated_glyph_baselines(gray):
    """Find two horizontal lines of individual letters farther apart than a logo."""
    size = gray.shape[0]  # 900 px square disc preview
    background = cv2.GaussianBlur(gray, (0, 0), 12)
    centers = []
    for ink in (cv2.subtract(background, gray), cv2.subtract(gray, background)):
        stats = cv2.connectedComponentsWithStats(np.uint8(ink > 22))[2][1:]
        x, y, w, h, area = stats.T
        radius = np.hypot(x + w/2 - size/2, y + h/2 - size/2)
        glyph = ((w >= 3) & (h >= 7) & (h <= 80) & (w >= .12*h) & (w <= 1.6*h)
                 & (area >= .15*w*h) & (area <= .95*w*h)
                 & (radius > .12*size) & (radius < .435*size))
        # A uniformly busy texture cannot supply individually distinguishable letters.
        if glyph.sum() > 900:
            continue
        x, w, h, bottom = x[glyph], w[glyph], h[glyph], (y+h)[glyph]
        order = np.argsort(x)
        for i in order:
            same_line = ((abs(bottom-bottom[i]) <= max(1.5, .05*h[i]))
                         & (h >= .55*h[i]) & (h <= 1.65*h[i]))
            rows = order[same_line[order]]
            gaps = x[rows][1:] - (x+w)[rows][:-1]
            overlap = x[rows][1:] < (x+.55*w)[rows][:-1]
            for group in np.split(rows, np.flatnonzero((gaps > 1.35*h[i]) | overlap)+1):
                if len(group) < 4 or i not in group:
                    continue
                xx, yy = x[group] + w[group]/2, bottom[group]
                height = np.median(h[group])
                if np.ptp(xx) < max(.07*size, 2.9*height):
                    continue
                slope, offset = np.polyfit(xx, yy, 1)
                if abs(slope) > math.tan(math.radians(.8)) or np.mean(abs(yy-(slope*xx+offset))) > max(.7, .025*height):
                    continue
                center = np.array([xx.mean(), yy.mean()])
                if any(np.linalg.norm(center-other) > .42*size for other in centers):
                    return True
                if not any(np.linalg.norm(center-other) < height for other in centers):
                    centers.append(center)
    return False


def frame_confirmed_by_glyphs(image, ppm):
    """Resolve a weak zero-degree OCR vote only if actual print supports the frame."""
    tilt = rect_tilt(image, ppm)
    if tilt is None or not 3 <= abs(tilt) <= PHOTO_LEVEL_MAX_DEG:
        return None
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (900, 900), interpolation=cv2.INTER_AREA)
    matrix = cv2.getRotationMatrix2D((450, 450), -tilt, 1)
    candidate = cv2.warpAffine(gray, matrix, (900, 900))
    if separated_glyph_baselines(candidate) and not separated_glyph_baselines(gray):
        return tilt
    return None


def rotate_keep_all(img, deg):
    """Turns a card around its centre without cutting anything off: the canvas grows along (owner, 2 Dec: when
    straightening, the four corners of the card just fell outside the image). What falls outside the card is
    transparent. cv2 angle: positive = anticlockwise."""
    src = img if img.ndim == 3 and img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    h, w = src.shape[:2]
    c, s_ = abs(math.cos(math.radians(deg))), abs(math.sin(math.radians(deg)))
    W, H = int(math.ceil(w * c + h * s_)), int(math.ceil(w * s_ + h * c))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    M[0, 2] += (W - w) / 2; M[1, 2] += (H - h) / 2
    return cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 0))


def level_cardsleeve_back(image, *, preserve_edges=False):
    """Square a small print tilt only when the inset stays in unprinted paper."""
    from scan_disc_baseline import fast_vision_rows
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)
    rows = fast_vision_rows(gray) or ()
    slopes = []
    for row in rows:
        fields = row.split('\t')
        if len(fields) != 3 or len(fields[1]) < 12:
            continue
        points = np.array([tuple(map(float, value.split(','))) for value in fields[2].split(';')])
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        if .18 <= x1 - x0 <= .8 and .006 <= y1 - y0 <= .045 and .08 < y0 < y1 < .92:
            slopes.append(line_slope(gray, (x0 * width, (1 - y1) * height, x1 * width, (1 - y0) * height)))
    tilt = remaining_tilt(slopes, limit=.12, spread=.10)
    if len(slopes) < 5 or not .12 <= abs(tilt) <= .40:
        return image, 0.0
    radians = abs(math.radians(tilt))
    inset_x = math.ceil(height * math.sin(radians) / 2) + 2
    inset_y = math.ceil(width * math.sin(radians) / 2) + 2
    # Inspect the complete band a rotated rectangle can lose, including corners.
    band_x, band_y = 2 * inset_x, 2 * inset_y
    borders = (gray[:band_y], gray[-band_y:], gray[:, :band_x], gray[:, -band_x:])
    if preserve_edges:
        return rotate_keep_all(image, -tilt), tilt
    if any(np.quantile(border, .005) < 170 for border in borders):
        return image, 0.0
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), -tilt, 1)
    corrected = cv2.warpAffine(image, transform, (width, height), flags=cv2.INTER_CUBIC)
    return corrected[inset_y:-inset_y, inset_x:-inset_x].copy(), tilt


def level_card(img, rows, min_agree=5):
    """Owner, 2 Dec: the straight text lines on a card are horizontal. If at least min_agree long lines agree about a
    small skew (0.15-3 degrees), straighten non-rectangular artwork on them. A fully covered rectangular
    crop stays square to its paper edges. Returns (image, degrees); 0.0 = nothing done."""
    import statistics
    kept = [a for _, a, w in rows if w >= .15 and abs(a) <= 3]
    if len(kept) < min_agree:
        return img, 0.0
    m = statistics.median(kept)
    agree = [a for a in kept if abs(a - m) <= .5]
    if len(agree) < min_agree or len(agree) < .6 * len(kept):
        return img, 0.0
    t = round(statistics.median(agree), 1)
    if abs(t) < .15:
        return img, 0.0
    # Text can be printed at a slight angle to the paper. Rotating a fully
    # covered crop on text alone would add empty wedges or remove real paper.
    if img.ndim != 3 or img.shape[2] != 4 or (
            img[:, :, 3].min() == np.iinfo(img.dtype).max):
        return img, 0.0
    return rotate_keep_all(img, -t), t


def frame_tilt(img, min_frac=.4):
    """Owner, 2 Dec (New Day front): long straight lines in the print (a printed frame) are straight. Degrees (image
    coordinates, y down) by which the card is skewed, if horizontal and vertical lines (each at least min_frac of
    the side, not on the cut itself) agree within 0.3 degrees; otherwise None."""
    import statistics
    g = img[:, :, :3] if img.ndim == 3 else img
    if img.ndim == 3 and img.shape[2] == 4:
        a_ = img[:, :, 3:4] / 255.0
        g = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
    k = 1200.0 / max(g.shape[:2])
    sm = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY) if sm.ndim == 3 else sm
    e = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    h, w = e.shape; m = int(.02 * max(h, w))
    e[:m] = e[-m:] = 0; e[:, :m] = e[:, -m:] = 0              # the cut itself does not count
    lines = cv2.HoughLines(e, 1, np.pi / 3600, int(min_frac * min(h, w)))
    hor, ver = [], []
    for r_, th_ in (lines[:40, 0] if lines is not None else []):
        d = math.degrees(th_)
        if abs(d - 90) <= 3:
            hor.append(d - 90)                                 # horizontal line: angle of the line (y down)
        elif d <= 3 or d >= 177:
            ver.append(d - 180 if d > 90 else d)               # vertical line: same direction of rotation
    if not hor or not ver:
        return None
    th, tv = statistics.median(hor), statistics.median(ver)
    return round((th + tv) / 2, 2) if abs(th - tv) <= .3 else None


def level_on_frame(img):
    """Straightens the card on frame_tilt (0.15-3 degrees); corners outside the image become transparent. (image,
    degrees)."""
    t = frame_tilt(img)
    if t is None or abs(t) < .15:
        return img, 0.0
    return rotate_keep_all(img, t), t


def maxi_inside(box):
    """Size (mm) of the inside of a maxi single card: square with a narrow strip, about 124-136 x 117-124."""
    L, S = max(box), min(box)
    return 124 <= L <= 136 and 117 <= S <= 124


def shape_part(part):
    """booklet_03 -> booklet, extra_01 -> extra, inside_02 -> inside; other names stay the same."""
    m = re.match(r'(booklet|extra|inside)_\d+$', part or '')
    return m.group(1) if m else part


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--window-detail', help='complete detail scan of a framed cover opening, at the same dpi')
    p.add_argument('scans', nargs='+'); p.add_argument('--part', required=True)
    p.add_argument('--local-photo', default='')
    p.add_argument('--paired-digipak-front', default='')
    p.add_argument('--discogs', default=''); p.add_argument('--out', required=True); p.add_argument('--work', required=True)
    p.add_argument('--decision', default=''); p.add_argument('--variant', default=''); p.add_argument('--format', default=''); p.add_argument('--release-dpi', type=float, default=0.0); p.add_argument('--year', default='')
    p.add_argument('--own-names', action='store_true')       # "Name files from Discogs" is off: the name of the scan, with the part behind it
    p.add_argument('--seam-level', action='store_true')       # option: even out the tone along the seams (edges from the normal run)
    p.add_argument('--level-vinyl', action='store_true')     # option: even out the brightness of plain light vinyl (scan_even)
    p.add_argument('--occurrence', type=int)    # Sleeve 0.5.53: the rank of this part among those with this name in scan order (insert, insert_2, ...)
    p.add_argument('--label-enlarged-mm', type=float, default=0.0)   # separate label from a side on which the label was already enlarged this many mm all around
    p.add_argument('--target', default='')                 # decision: replace exactly this file (not another part with the same name)
    a = p.parse_args()
    folder = os.path.dirname(os.path.abspath(a.scans[0]))
    stored = remembered(a.out,a.scans) or remembered(folder,a.scans)
    decision = json.loads(a.decision) if a.decision else stored
    if a.decision and (a.part == 'sticker' or a.part in ('labela', 'labelb', 'labelc', 'labeld')):
        save_decision(folder,a.scans,a.part,decision)
    if a.part == 'sticker':
        sticker_route(a, decision); return
    if a.part in ('labela', 'labelb', 'labelc', 'labeld'):
        label_route(a, decision); return
    import scan_cd_facts as SF
    fmt_note = None
    fmt = a.format
    if not fmt and a.discogs:
        try:
            fmt = release_format(a.discogs)
        except Exception as e:                             # Discogs cannot be reached: the slot determines the format, with a message
            fmt_note = f'the format (cd or vinyl) could not be read from Discogs ({e}); taken from the slot'
    fmt = fmt or ('cd' if a.part.startswith('cd') else 'vinyl')
    if fmt.startswith('cd') and shape_part(a.part) == 'extra' and len(a.scans) == 1:
        import scan_dpi
        from scan_round_print import compact_scan, round_print_outline

        dpi = scan_resolution(a.scans[0], a.release_dpi)
        size = scan_dpi.size_px(a.scans[0])
        if dpi and size and compact_scan(*(side * 25.4 / dpi for side in size)):
            source = cv2.imread(a.scans[0], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            outline = round_print_outline(source, dpi / 25.4) if source is not None else None
            if outline is not None:
                if a.decision:
                    save_decision(folder, a.scans, a.part, decision)
                sticker_route(a, decision, round_print=(source, outline))
                return
    if fmt in ('cd', 'cd-maxi', 'cd-slimjewel') and (
            (shape_part(a.part) == 'inside' and len(a.scans) == 2) or (a.part == 'outside' and len(a.scans) == 1)):
        fmt = 'cd-foldout'
    fact_part = shape_part(a.part) if shape_part(a.part) in SF.SHAPES[fmt] else ('insert' if a.part.startswith('insert') else 'front')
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
    already = already_cut(a.scans[0], SF.SHAPES[fmt][fact_part], a.release_dpi,
                          VINYL_INSET_MM if fmt == 'vinyl' and fact_part.startswith('side') else 0.0) if len(a.scans) == 1 else None
    # Fact: only transparency all around proves that an image was already cut out. A normal scan with the right outer
    # size can still have lid around it (white sleeve on white lid, placed at an angle): first really search for
    # edges; only if that finds nothing, 'already cut out'.
    opaque_fallback = None
    label_pick = None                                       # scan with the sharpest label (searched once)
    if already and not already[1].get('transparent'):
        opaque_fallback, already = already, None
    opencv_kind = None
    separate_maxi = False
    maxi_geometry = {}
    compact_maxi_geometry = {}
    if not already and len(a.scans) == 1 and fmt.startswith('cd'):
        import scan_cd_opencv
        dpi0 = scan_resolution(a.scans[0], a.release_dpi)
        try:
            opencv = None
            if (fmt in ('cd-digipak', 'cd-digisleeve')
                    and (fact_part in ('front', 'back') or a.part.startswith('inside_'))
                    and decision.get('crop') != 'keep'):
                from scan_digipak import crop as crop_digipak

                panel_edges = []
                panel = crop_digipak(a.scans[0], dpi0, fact_part, edge_notes=panel_edges,
                                     paired_front=a.paired_digipak_front or None,
                                     photos=(lambda: release_photos(a.discogs)) if a.discogs else None)
                if panel is not None:
                    opencv = panel, 'digipak panel (four measured paper edges)'
                    if panel_edges:
                        result['digipak_source_edge_inset'] = panel_edges
            if opencv is None:
                if decision.get('crop') == 'keep':
                    opencv = scan_cd_opencv.crop(a.scans[0], a.part, fmt, dpi0, separate_maxi=False)
                else:
                    opencv = scan_cd_opencv.crop(a.scans[0], a.part, fmt, dpi0)
        except (ValueError, cv2.error, IndexError, np.linalg.LinAlgError) as error:
            print(f'OpenCV crop unavailable: {error}',file=sys.stderr)
            opencv = None
        if opencv is None and a.part in ('front', 'insert') and fmt in ('cd', 'cd-maxi', 'cd-slimjewel') and a.discogs:
            from scan_cd_sheet import crop_open_maxi
            try:
                edge_notes = []
                opened = crop_open_maxi(a.scans[0], release_photos(a.discogs), dpi0, a.part,
                                        geometry=maxi_geometry, edge_notes=edge_notes)
                if opened is not None:
                    opencv = opened, f'maxi {a.part} (open fold)', edge_notes
            except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
                print(f'Open maxi {a.part} not confirmed: {error}', file=sys.stderr)
        if opencv is not None:
            image, opencv_kind, *crop_notes = opencv
            separate_maxi = opencv_kind.endswith(scan_cd_opencv.SEPARATE_MAXI)
            if crop_notes:
                result['why'].extend(crop_notes[0])
            if separate_maxi:
                result['separate_maxi_evidence'] = crop_notes[1]
            if opencv_kind == 'disc' and len(crop_notes) > 1:
                result['cd_spindle_check'] = crop_notes[1]
            if opencv_kind.endswith('(measured coloured backing)') and len(crop_notes) > 1:
                compact_maxi_geometry = crop_notes[1]
            already = (image, {'mm': [round(p*25.4/dpi0,1) for p in image.shape[1::-1]],
                               'dpi': dpi0, 'dpi_from_size': False})
            opaque_fallback = None
            if opencv_kind == 'maxi insert (dark scanner background)':
                fmt = 'cd-maxi-inside'
            elif opencv_kind.startswith('maxi '):
                fmt = 'cd-maxi'
            result['crop_backend'] = opencv_kind
        elif fmt == 'cd-maxi' and a.part == 'front':
            # Let the standard fallback measure the square and then check the flap on opened maxi fronts.
            fmt = 'cd'
    if a.decision:
        save_decision(a.out if opencv_kind else folder,a.scans,a.part,decision)
    if not already and fmt == 'cd' and fact_part == 'insert' and len(a.scans) == 1 and a.discogs:
        # Fact (owner, 3 Dec): a maxi single opened on coloured paper. The free panel, with its notches, is the
        # insert.
        import scan_cd_sheet
        open_card = scan_cd_sheet.panel(a.scans[0], release_photos(a.discogs), scan_resolution(a.scans[0], a.release_dpi))
        if open_card:
            already = (open_card['img'], {'mm': open_card['mm'], 'dpi': scan_resolution(a.scans[0], a.release_dpi),
                                          'dpi_from_size': False, 'transparent': True, 'open_card': {k: v for k, v in open_card.items() if k != 'img'}})
            opaque_fallback = None; fmt = 'cd-maxi'
    if already:
        # Fact: this image already has exactly the size of this part: it was already cut out.
        img0, note = already
        cv2.imwrite(crop, img0)
        json.dump({'verdict': 'GOOD', 'why': [], 'dpi': note['dpi'], 'already_cut': note}, open(crop + '.facts.json', 'w'))
        result['applied'] = f'already cut ({note["mm"][0]} x {note["mm"][1]} mm matches the facts); not cropped again' + (' (no resolution in the file: taken from the known size)' if note.get('dpi_from_size') else '')
        if opencv_kind:
            result['applied'] = f'OpenCV cut: {opencv_kind}'
        if result.get('digipak_source_edge_inset'):
            result['applied'] += ' removed edge shadow or backing confirmed in the native scan'
        if note.get('open_card'):
            result['applied'] = (f'opened card on coloured paper: the free panel ({note["mm"][0]} x {note["mm"][1]} mm) cut on its measured edge, '
                                 'the front beyond the fold left out')
        st = subprocess.CompletedProcess([], 0, '', '')
    elif len(a.scans) == 1:
        # one scan: nothing to stitch; the scan itself is the whole image
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        dpi0 = scan_resolution(a.scans[0], a.release_dpi)
        with Image.open(a.scans[0]) as im:
            w0, h0 = im.size
            rgba = im.convert('RGBA')
        ox = oy = 0
        short_mm, long_mm = sorted(pixels / dpi0 * 25.4 for pixels in (w0, h0)) if dpi0 else (0, 0)
        trimmed_spread = fmt.startswith('cd') and fact_part in ('outside', 'inside') and short_mm >= 115 and long_mm >= 180
        compact_print = fmt.startswith('cd') and fact_part == 'extra' and 70 <= short_mm <= 106 and 100 <= long_mm <= 160
        if (short_mm > GLASS_MIN_MM or trimmed_spread or compact_print) and SF.SHAPES[fmt][fact_part][0] == 'rect':
            # Measure the card before refining its edges, including spreads stored with less lid visible.
            box = card_on_glass_px(rgba, dpi0)
            if box:
                m = GLASS_MARGIN_MM / 25.4 * dpi0
                ox, oy = max(0, int(box[0] - m)), max(0, int(box[1] - m))
                rgba = rgba.crop((ox, oy, min(w0, int(box[2] + m) + 1), min(h0, int(box[3] + m) + 1)))
                fine = card_on_glass_px(rgba, dpi0, 12.0)          # once more on the crop, finer (about 0.1 mm)
                if fine:
                    box = (0, 0, 0, 0) + fine[4:]
                os.environ['SLEEVE_CARD_MM'] = f'{box[4]:.2f},{box[5]:.2f}'   # fact for scan_cd_facts: the size of the paper
                mf = SF.SHAPES['cd-maxi']['front']
                if fmt == 'cd' and fact_part == 'insert' and mf[1][0] <= box[4] <= mf[1][1] and mf[2][0] <= box[5] <= mf[2][1]:
                    # fact: this paper has the size of a maxi front card with flap; the insert is its inside
                    fmt = 'cd-maxi-inside'
                    result['applied'] = (result.get('applied', '') + ' the inside of a maxi-single front card (same card, same size)').strip()
                result['applied'] = (result.get('applied', '') + f' card found on the scanner glass ({box[4]:.1f} x {box[5]:.1f} mm); '
                                     'the rest of the lid left out').strip()
        rgba.save(raw)
        json.dump({'scale': 1, 'dpi': dpi0 or 300.0, 'scans': [{'scan': os.path.basename(a.scans[0]),
                   'corners': [[-ox, -oy], [w0 - ox, -oy], [w0 - ox, h0 - oy], [-ox, h0 - oy]]}]}, open(raw + '.scans.json', 'w'))
        st = subprocess.CompletedProcess([], 0, '', '')
        if not dpi0:
            result['why'].append('the scan has no resolution (dpi) stored; 300 dpi assumed for the size facts')
    else:
        scans_in = a.scans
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
                    subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), edge_raw, fact_part, '--format', fmt, '--out', edge_crop], capture_output=True, text=True)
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
                if fmt == 'vinyl' and fact_part.startswith('side') and len(a.scans) > 1:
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
            if mapped is None:
                result['why'].append('option A: the two merges could not be laid on each other; cut on the scans with the white lid')
            else:
                cut_circle = mapped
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
    if not already and fmt == 'vinyl' and fact_part.startswith('side') and len(a.scans) > 1:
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
                    note, err = paste_label(target, lpath, ldpi, lothers, label_data=(lab, lfacts))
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
            and os.environ.get('SLEEVE_LABEL_EXPAND_MM') == '1'
            and 'user retouch: paper label and printing enlarged' not in result.get('applied', '')):
        result['why'].append('label enlargement requested but not applied: no independently confirmed paper mask was placed')
    if result.get('light_correction'):
        skipped = [x for x in result['light_correction'] if 'not corrected' in x]
        result['applied'] = (result.get('applied', '') + f' light correction per scanner column ({len(a.scans) - len(skipped)} of {len(a.scans)} scans'
                             + (f'; not on {", ".join(x.split()[1] for x in skipped)}: other glass' if skipped else '') + ')'
                             + ' exposure of the partial scans kept as scanned (transparent vinyl)').strip()
    if fmt == 'cd-foldout' and fact_part == 'inside' and not already:
        import scan_cd_opencv
        from scan_cd_sheet import crop_reverse_spread

        dpi0 = scan_resolution(raw, a.release_dpi)
        try:
            spread = crop_reverse_spread(raw, dpi0)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            result['why'].append(f'the unfolded card edge needs review: {error}')
        else:
            if not cv2.imwrite(crop, spread):
                raise OSError('Could not save the unfolded paper crop')
            json.dump({'verdict': 'GOOD', 'why': [], 'dpi': dpi0}, open(crop + '.facts.json', 'w'))
            opencv_kind = 'foldout paper'
            result['crop_backend'] = opencv_kind
            result['applied'] = 'OpenCV cut on the measured edges of the folded card'
            already = True
    if not already:
        step('finding the edges and cutting out')
    fe = subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), raw, fact_part, '--format', fmt, '--out', crop] + (['--pixels', level_raw] if levelled else [])
                        + (['--cut-circle', ','.join(f'{v:.2f}' for v in cut_circle)] if cut_circle else []), capture_output=True, text=True) if not already else subprocess.CompletedProcess([], 0, '', '')
    facts_log(fe, fact_part, crop)
    if levelled and facts_levelled(crop):
        result['applied'] = (result.get('applied', '') + ' tone levelled across the seams').strip()
    try:
        facts = json.load(open(crop + '.facts.json'))
    except (OSError, ValueError):
        facts = None
    # maxi single (owner, 29 Nov): if the insert measures about 128 x 121 (square + strip), it is the inside of a maxi
    # single card: measure again with that size
    if not already and fmt == 'cd' and fact_part == 'insert' and facts and facts.get('verdict') != 'FAILED':
        b_ = facts.get('precise_mm') or facts.get('box_mm')
        if b_ and len(b_) >= 4 and maxi_inside((b_[2], b_[3])):
            os.replace(crop + '.facts.json', crop + '.square.json')
            facts_log(subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), raw, fact_part, '--format', 'cd-maxi', '--out', crop], capture_output=True, text=True), fact_part, crop)
            try:
                f2 = json.load(open(crop + '.facts.json'))
            except (OSError, ValueError):
                f2 = None
            if f2 and f2.get('verdict') != 'FAILED':
                facts, fmt = f2, 'cd-maxi'
                result['applied'] = (result.get('applied', '') + ' measured as the inside of a maxi-single card (square with a strip)').strip()
            else:
                os.replace(crop + '.square.json', crop + '.facts.json')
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
            # fact (owner, 2 Dec): a maxi single front has a flap with the tracklist (about 160 x 121). If the flap
            # size finds an edge that encloses the square edge and is at least 20 mm wider, that is the real edge.
            sq = (facts.get('precise_mm') or facts.get('box_mm')) if fact_part == 'front' else None
            if sq and len(sq) >= 4:
                os.replace(crop, crop + '.square.png'); os.replace(crop + '.facts.json', crop + '.square.json')
                step('measuring as a maxi-single front with a flap')
                facts_log(subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), raw, fact_part, '--format', 'cd-maxi', '--out', crop], capture_output=True, text=True), fact_part, crop)
                try:
                    f2 = json.load(open(crop + '.facts.json'))
                except (OSError, ValueError):
                    f2 = None
                m = (f2 or {}).get('precise_mm') or (f2 or {}).get('box_mm')
                if f2 and f2.get('verdict') != 'FAILED' and maxi_front_encloses(sq, m):
                    facts, fmt = f2, 'cd-maxi'
                    result['applied'] = (result.get('applied', '') + ' measured as a maxi-single front with its tracklist flap').strip()
                    os.remove(crop + '.square.png'); os.remove(crop + '.square.json')
                else:
                    os.replace(crop + '.square.png', crop); os.replace(crop + '.square.json', crop + '.facts.json')
            first = 'keep'
        if first and first != 'keep':
            os.replace(crop, crop + '.jewel.png'); os.replace(crop + '.facts.json', crop + '.jewel.json')
        chosen = None
        for alt in ([] if first == 'keep' else ('cd-slimjewel', 'cd-cardsleeve', 'cd-digipak')):
            if fact_part not in SF.SHAPES[alt] or SF.SHAPES[alt][fact_part] == SF.SHAPES['cd'].get(fact_part):
                continue
            step('measuring against other CD packagings')
            subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), raw, fact_part, '--format', alt, '--out', crop], capture_output=True, text=True)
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
    if (fmt == 'cd-slimjewel' and len(a.scans) == 1 and not already
            and facts and facts.get('weak_sides') and facts.get('verdict') == 'DOUBT'
            and decision.get('crop') not in ('keep', 'square')):
        from scan_maxi_final import print_crossings

        dpi0 = facts.get('dpi') or 300.
        proposed = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        crossings = []
        if proposed is not None and proposed.ndim == 3:
            try:
                crossings = print_crossings(proposed, a.scans[0], dpi0)
            except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
                print(f'Could not verify the square crop against the scan: {error}', file=sys.stderr)
        if crossings:
            source = cv2.imread(a.scans[0], cv2.IMREAD_UNCHANGED)
            if source is not None:
                if not cv2.imwrite(crop, source):
                    raise OSError('Could not save the preserved scan')
                note = 'source print continues over the proposed ' + ' and '.join(crossings) + ' cut'
                facts = dict(verdict='DOUBT', why=[note], dpi=dpi0, already_cut={'kept_source': True})
                with open(crop + '.facts.json', 'w') as stream:
                    json.dump(facts, stream)
                result['applied'] = 'kept the full source for review because the square crop would remove print'
                result['paper_source_print_crossings'] = crossings
    if facts is None:
        result.update(verdict='FAILED', why=[fe.stderr.strip().splitlines()[-1] if fe.stderr.strip() else 'cropping failed'])
        print(json.dumps(result)); return
    if facts.get('verdict') == 'FAILED' and a.part == 'inside' and fmt == 'vinyl' and not already:
        # Fact: an opened sleeve is two panels (about 62 x 31 cm). If that does not fit these scans but a separate
        # sheet does, it is a separate sheet: the measured shape decides (as for CD packaging).
        step('no opened gatefold in these scans; measuring as a single sheet')
        subprocess.run([PY, os.path.join(HERE, 'scan_cd_facts.py'), raw, 'insert', '--format', fmt, '--out', crop], capture_output=True, text=True)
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
    if facts.get('spread_edge_recovery'):
        result['spread_edge_recovery'] = facts['spread_edge_recovery']
    why = result['why'] + list(facts.get('why', []))
    if facts.get('maxi_flap_cut_mm'):
        # fact (owner, 3 Dec, opened scans): when closed, the flap of the front sticks out behind this panel; where
        # the panel itself ends cannot be seen white on white, and the cut also takes the narrow piece of the panel
        why.append('the inside of a folded maxi-single: its narrow end cannot be told from the flap behind it. '
                   'Scan the card opened, on coloured paper')
    if facts.get('message'):
        result['message'] = facts['message']
    img = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
    render_crop = crop
    legacy_photo_rotation = None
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
    # These cutters have already validated the four-edge measurements, including
    # a digipak front scanned with its spine and hinge.
    measured_panel = opencv_kind in ('jewelcase paper', 'digipak panel (four measured paper edges)',
                                    'maxi reverse panel (measured coloured backing)',
                                    'maxi reverse panel (source-fitted coloured backing)')
    if spec[0] == 'rect' and img is not None and not measured_panel:
        wm, hm = img.shape[1] / dpi * 25.4, img.shape[0] / dpi * 25.4
        (wl, wh), (hl, hh) = spec[1], spec[2]
        fits = lambda W, H: wl - 1 <= W <= wh + 1 and hl - 1 <= H <= hh + 1
        glass_ = isinstance(facts, dict) and facts.get('outer_paper_edge') and facts.get('card_on_glass_mm')
        if glass_:
            # fact: the paper on the glass was measured and the cut follows that edge (except for the edge line rule):
            # that is the size of this card, also if it is not a standard size (promo card 128 x 127: front and back)
            gl_, gs_ = facts['card_on_glass_mm']
            if facts.get('maxi_flap_cut_mm'):
                # fact (owner, 3 Dec): the inside of a maxi card is the main panel; the narrower flap was cut off
                gl_, gs_ = sorted((gl_ - float(facts['maxi_flap_cut_mm']), gs_), reverse=True)
            fits =lambda W, H, f0=fits: f0(W, H) or (gl_ - 4 <= W <= gl_ + 1 and gs_ - 4 <= H <= gs_ + 1)
        if not (fits(wm, hm) or fits(hm, wm)) and not (isinstance(facts, dict) and (facts.get('loose_sheet_mm') or (fmt == 'vinyl' and fact_part == 'insert' and facts.get('already_cut')))):
            # (a separate sheet of its own size, measured in scan_facts, need not have the standard size)
            why.append(f'measured {wm:.1f} x {hm:.1f} mm, but this packaging is {wl}-{wh} x {hl}-{hh} mm: check the packaging choice')
    # upright
    local_photo = cv2.imread(a.local_photo, cv2.IMREAD_COLOR) if a.local_photo else None
    if a.local_photo and local_photo is None:
        why.append('the local reference photo could not be read')
    photo_source = 'local reference photo' if local_photo is not None else 'Discogs photo'
    check_shape = img.shape
    check_rotation = 0
    words_note = None
    disc = SF.SHAPES[fmt][fact_part][0] == 'disc'
    try:
        words = release_words(a.discogs, disc=disc) if a.discogs else []
    except Exception as e:                                 # cutting is done: we do not throw that away because of a faltering connection
        words, words_note = [], f'which way is up: the text of the release could not be fetched from Discogs ({e})'
    fixed_opencv_turn = opencv_kind and (decision.get('rotate') in (0, *ROTATE)
                                         or decision.get('crop') == 'keep'
                                         or opencv_kind.startswith('maxi '))
    import scan_upright as _R
    # Dark, reflective print can be unreadable in a general OCR pass. Two
    # parallel known tracks in a single orientation already establish the angle.
    recovered = None
    if opencv_kind == 'disc' and not fixed_opencv_turn and _R.TESSERACT_CD:
        from scan_disc_baseline import faint_track_turn

        native = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        if native is not None:
            recovered = faint_track_turn(native, words)
    local_disc_match = None
    if disc and local_photo is not None and not fixed_opencv_turn:
        native = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        if native is not None:
            local_disc_match = orient_by_photos(native, [local_photo], disc=True)
    confirmed_faint_tracks = recovered is not None and local_disc_match is None
    edge_text = None
    if (not fixed_opencv_turn and a.part.startswith('inside_')
            and any(note.get('kind') == 'inner_hinge' for note in result.get('digipak_source_edge_inset', []))):
        edge_text = digipak_margin_text(img, dpi)
    if fixed_opencv_turn:
        turn = decision.get('rotate') or 0
        img = cv2.rotate(img, ROTATE[turn]) if turn else img
        result['upright'] = {'rotate_clockwise': turn, 'verdict': 'GOOD', 'read_upright': []}
    elif edge_text is not None:
        turn, lines = edge_text
        img = cv2.rotate(img, ROTATE[turn]) if turn else img
        check_rotation = turn
        result['upright'] = {'verdict': 'GOOD', 'rotate_clockwise': turn,
                             'read_upright': lines[:8] + ['matching direction from small text on the retained panel']}
        result['applied'] += ' upright from the printed text at the inside edge'
    elif confirmed_faint_tracks:
        angle, tracks = recovered
        result['upright'] = {'verdict': 'GOOD', 'rotate_clockwise': angle,
                             'read_upright': tracks + ['parallel track baselines confirmed with macOS text recognition']}
        check_rotation = angle
        result['applied'] = (result.get('applied', '') + ' upright from faint printed tracks').strip()
    elif True:                                             # also without Discogs text: then the text Sleeve reads itself determines the orientation
        args = [PY, os.path.join(HERE, 'scan_upright.py'), crop, '--words', os.path.join(a.work, 'words.json'), '--out', up]
        json.dump(words, open(os.path.join(a.work, 'words.json'), 'w'))
        if disc:
            args += ['--disc', '--dpi', str(dpi)] + (['--lanczos'] if fmt == 'vinyl' else [])   # sharper rotation (vinyl)
        if opencv_kind == 'cardsleeve' and fact_part == 'back':
            args += ['--card-back']
        if render_crop != crop:
            args += ['--pixels', render_crop]
        engine = 'Tesseract' if _R.TESSERACT_CD else 'macOS text recognition'
        step('macOS text recognition is not answering: setting it upright with the Discogs photo' if _R.ocr_unavailable()
             else f'reading text to set it upright ({engine})' + (' and straightening the label' if disc else ''))
        ro = subprocess.run(args, stdout=subprocess.PIPE, text=True)
        try:
            upright = json.loads(ro.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            upright = {'verdict': 'DOUBT'}
        sp_ = SF.SHAPES.get(fmt, {}).get(fact_part)
        votes_ = upright.get('known_text_per_rotation') or {}
        if (not disc and fmt.startswith('cd') and fact_part in ('back', 'inlay') and sp_ and sp_[0] == 'rect'
                and sp_[1][0] > sp_[2][1] and upright.get('verdict') == 'GOOD' and votes_):
            # fact: a back card (and the inlay behind it) lies down: long and low, the spines left and right (Who's
            # Your Momma: the spine text read 'upright' and put the card on end, the tracklist sideways). Then the
            # best horizontal orientation.
            base_ = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
            if base_ is not None:
                hh_, ww_ = base_.shape[:2]
                lying = lambda q: (int(q) % 180 == 0) == (ww_ >= hh_)
                if not lying(upright.get('rotate_clockwise') or 0):
                    alt = {int(q): v for q, v in votes_.items() if lying(q) and v > 0}
                    if alt:
                        q_ = max(alt, key=alt.get)
                        cv2.imwrite(up, cv2.rotate(base_, ROTATE[q_]) if ROTATE.get(q_) is not None else base_)
                        upright = dict(upright, rotate_clockwise=q_,
                                       read_upright=(upright.get('read_upright') or [])[:6] + ['a back card lies landscape (spines left and right)'])
                    else:
                        upright = dict(upright, verdict='DOUBT')
        result['upright'] = {k: upright.get(k) for k in ('rotate_clockwise', 'verdict', 'read_upright')}
        turned = cv2.imread(up, cv2.IMREAD_UNCHANGED) if os.path.exists(up) else None
        if upright.get('verdict') == 'GOOD' and local_disc_match is None:
            if turned is not None:
                img = turned
                check_rotation = upright.get('rotate_clockwise')
            outside_spread = fact_part == 'outside' and fmt in ('cd-digipak', 'cd-digisleeve', 'cd-foldout')
            if (a.discogs or local_photo is not None) and fmt.startswith('cd') and (fact_part == 'front' or outside_spread):
                # Flap and spine text can be perpendicular to the cover.
                # On an outside spread register against the front artwork.
                base_ = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
                photos = ([local_photo] if local_photo is not None else release_photos(a.discogs)) if base_ is not None else []
                got = orient_by_photos(base_, photos[:1] if outside_spread else photos) if photos else None
                if got and int(got[0]) % 360 != int(upright.get('rotate_clockwise') or 0) % 360:
                    q_ = int(got[0]) % 360
                    img = cv2.rotate(base_, ROTATE[q_]) if q_ else base_
                    check_rotation = q_
                    result['upright'] = {'rotate_clockwise': q_, 'verdict': 'GOOD',
                                         'read_upright': [f'{photo_source} of this front ({got[1]} matching points)']}
                    result['applied'] = (result.get('applied', '') + f' upright from the {photo_source} of the front').strip()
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
            elif not local_disc_match and title_only and title_lines(upright.get('read_upright')) >= 2 and disc:
                # owner, 2 Dec (Together Alone EMI album): if artist and title (two or more lines) read in the same
                # direction, that is the orientation of the CD; no tracklist needed
                result['applied'] = (result.get('applied', '') + ' set upright on the artist and title').strip()
                result['upright']['verdict'] = 'GOOD'
            elif not local_disc_match and title_only and not (disc and _R.TESSERACT_CD):
                why.append('which way is up: the label was set straight on the title only (no tracklist read); a title can be printed at an angle')
            else:
                # Cross-check a lone CD heading, or replace a missing orientation, with a matching photo.
                orientation_source = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if render_crop != crop else base
                if local_photo is not None:
                    match = local_disc_match or orient_by_photos(orientation_source, [local_photo], disc)
                    got = (*match, 'chosen photo') if match else None
                else:
                    # The loose panels of another pressing can have a
                    # different fold or no corresponding artwork.
                    loose_inner_panel = (opencv_kind == 'digipak panel (four measured paper edges)'
                                         and a.part.startswith('inside_'))
                    got = None
                    if a.discogs:
                        got = discogs_orientation(orientation_source, a.discogs, disc,
                                                  same_release_only=loose_inner_panel,
                                                  allow_cd_hint=opencv_kind == 'disc')
                if isinstance(got, ConfirmedCDPhoto):
                    check_rotation = got.angle
                    img = scan_cd_opencv.rotate_disc(orientation_source, got.angle)
                    result['upright'] = {'rotate_clockwise': got.angle, 'text_tilt_deg': 0.,
                                         'verdict': 'GOOD',
                                         'read_upright': [f'release text confirmed with CD photo hint ({got.points} matching points)']}
                    result['verified_print_angle'] = {'basis': 'CD photo hint confirmed by printed rows',
                                                      'rows': got.rows, 'residual_deg': round(got.residual, 3)}
                    result['applied'] = (result.get('applied', '') +
                                         ' upright from the CD photo hint, confirmed on printed text').strip()
                elif got:
                    ang_d, nk, src_ = got
                    check_rotation = ang_d
                    if disc:
                        hh, ww = base.shape[:2]
                        center = (ww / 2, hh / 2)
                        Rm = cv2.getRotationMatrix2D(center, -ang_d, 1.0)
                        img = cv2.warpAffine(base, Rm, (ww, hh), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
                        if not opencv_kind and fmt.startswith('cd'):
                            legacy_photo_rotation = (base, ang_d)
                    else:
                        img = cv2.rotate(base, ROTATE[int(ang_d)]) if int(ang_d) else base
                    result['upright'] = {'rotate_clockwise': round(ang_d, 1), 'verdict': 'GOOD', 'read_upright': [f'{photo_source} ({nk} matching points, {src_})']}
                    result['applied'] = (result.get('applied', '') + f' upright from the {photo_source}').strip()
                elif upright.get('verdict') == 'READABLE':
                    # fact: other text on this part clearly reads in one orientation
                    if turned is not None:
                        img = turned
                        check_rotation = upright.get('rotate_clockwise')
                    result['upright'] = {'rotate_clockwise': upright.get('rotate_clockwise'), 'verdict': 'GOOD', 'read_upright': upright.get('read_upright')}
                    result['applied'] = (result.get('applied', '') + ' upright from readable text').strip()
                elif not disc and (wturn := word_orientation(_R.read_image(base[:, :, :3] if base.ndim == 3 else base))) is not None:
                    # fact: real words read in exactly one orientation (You And I: 'You')
                    img = cv2.rotate(base, ROTATE[wturn]) if wturn else base
                    check_rotation = wturn
                    result['upright'] = {'rotate_clockwise': wturn, 'verdict': 'GOOD', 'read_upright': ['dictionary words in one orientation only']}
                    result['applied'] = (result.get('applied', '') + ' upright from words that read in one orientation only').strip()
                elif (not disc and opencv_kind == 'cardsleeve' and fact_part == 'front'
                      and (reading := confirmed_card_reading(base)) is not None):
                    check_rotation, evidence = reading
                    img = cv2.rotate(base, ROTATE[check_rotation]) if check_rotation else base
                    result['upright'] = dict(rotate_clockwise=check_rotation, verdict='GOOD', read_upright=evidence)
                    result['applied'] = (result.get('applied', '') + ' upright from repeated printed words and a contrast check').strip()
                elif not disc and (turn := face_orientation(base)) is not None:
                    # fact: a face is upright (GF booklet: a full-page face, no text, no Discogs photo)
                    img = cv2.rotate(base, ROTATE[turn]) if turn else base
                    check_rotation = turn
                    result['upright'] = {'rotate_clockwise': turn, 'verdict': 'GOOD', 'read_upright': ['face (upright)']}
                    result['applied'] = (result.get('applied', '') + ' upright from a face').strip()
                else:
                    if title_only and disc and _R.TESSERACT_CD:
                        result['upright']['verdict'] = 'DOUBT'
                        why.append('which way is up: a single heading cannot confirm the angle and no Discogs photo matches clearly')
                    elif disc and 'level: none' in (upright.get('read_upright') or []):
                        why.append('which way is up: label text was read, but no track rows could be levelled')
                    else:
                        why.append('which way is up: no text could be read clearly' + (', and no Discogs photo matches clearly' if a.discogs else ''))
    elif decision.get('rotate') in ROTATE or decision.get('rotate') == 0:
        # no text to read, but you said how it must be: that applies (0.5.29 ignored this)
        if decision['rotate']:
            img = cv2.rotate(img, ROTATE[decision['rotate']])
            check_rotation = decision['rotate']
        result['applied'] = (result.get('applied', '') + f' rotated {decision["rotate"]}').strip()
    else:
        why.append(words_note or 'which way is up: no Discogs release, so no known text to read')
    # level the label (owner, 29 Nov). Fact: straight text lines on a CD label are horizontal, and a small printed
    # frame (logo) is straight. Order: normal text, text on a contrast-enhanced channel (copper/metallic print, GF
    # cd), the edges of a frame. Also if the orientation of the text was read but could not be levelled.
    up_ = result.get('upright') or {}
    level_failed = any(k in w_ for w_ in why for k in LEVEL_ONLY_DOUBTS)
    print_rule_tilt = 0. if result.get('verified_print_angle') else None  # The photo hint is already levelled.
    if (opencv_kind == 'disc' and not fixed_opencv_turn and decision.get('rotate') is None
            and up_.get('verdict') == 'GOOD'
            and any((line.startswith('Discogs photo (') and line.endswith('this release)'))
                    or line.startswith('local reference photo (')
                    for line in up_.get('read_upright') or [])):
        from scan_disc_baseline import separated_print_rules
        photo_turn = up_['rotate_clockwise']
        native = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        print_rule_tilt = separated_print_rules(scan_cd_opencv.rotate_disc(native, photo_turn))
        del native
        if print_rule_tilt is not None:
            up_['text_tilt_deg'] = print_rule_tilt
            result['applied'] += f' label levelled on separated printed rules ({print_rule_tilt:+.2f}°)'
    if (print_rule_tilt is None and not confirmed_faint_tracks and not fixed_opencv_turn and disc and fmt.startswith('cd')
            and img is not None and decision.get('rotate') is None and levelling_allowed(up_, why)):
        flat_ = img[:, :, :3] if img.ndim == 3 and img.shape[2] == 4 else img
        if img.ndim == 3 and img.shape[2] == 4:
            a_ = img[:, :, 3:4] / 255.0
            flat_ = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
        from_photo = any(line.startswith(('Discogs photo (', 'local reference photo (')) for line in up_.get('read_upright') or [])
        max_angle = PHOTO_LEVEL_MAX_DEG if from_photo else 60
        # A matched photo already establishes the turn. Wide corrections from
        # local rows can follow tangents of print around the rim instead.
        tilt, how = initial_disc_text_tilt(flat_, up_, max_angle), 'its straight text lines'
        if tilt is None:
            tilt, how = disc_text_tilt(enhanced_text_rows(flat_), min_width=.04, min_agree=4,
                                       max_angle=max_angle), 'its text lines (contrast enhanced)'
        if (tilt == 0 and dpi and up_.get('verdict') == 'GOOD'
                and any(line.startswith('level: largest text:') for line in up_.get('read_upright') or ())):
            measured = frame_confirmed_by_glyphs(flat_, float(dpi)/25.4)
            if measured is not None:
                tilt, how = measured, 'a printed frame confirmed by two separate letter baselines'
        if (a.format == 'cd-slimjewel' and img.ndim == 3 and img.shape[2] == 4 and up_.get('verdict') == 'GOOD'
                and any(line.startswith('level: largest text:') for line in (up_.get('read_upright') or []))
                and (tilt is None or abs(tilt) < 4)):
            separated = separated_print_tilt(img)
            if separated:
                tilt, how = separated, 'straight print above and below the hub'
        if tilt is None and dpi:
            tilt, how = rect_tilt(flat_, float(dpi) / 25.4), 'a printed frame (logo)'
        if tilt is None and level_failed:
            tilt, how = marked_frame_tilt(flat_), 'two print marks confirmed by parallel artwork edges'
        if tilt is not None:
            hh, ww = img.shape[:2]
            turned = cv2.warpAffine(flat_, cv2.getRotationMatrix2D((ww / 2, hh / 2), -tilt, 1.0), (ww, hh),
                                    flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)) if tilt else flat_
            rest = remaining_tilt(text_slopes(turned))
            if rest:
                tilt = round(tilt + rest, 2)
            if tilt:
                Rm = cv2.getRotationMatrix2D((ww / 2, hh / 2), -tilt, 1.0)
                img = cv2.warpAffine(img, Rm, (ww, hh), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
                result['applied'] = (result.get('applied', '') + f' label levelled on {how} ({tilt:+.{2 if rest else 1}f}°)').strip()
            result.setdefault('upright', {})['text_tilt_deg'] = tilt
            if level_failed and (not _R.TESSERACT_CD or any(not item.startswith(('level:', 'direction from ')) and item != 'title only'
                                    for item in (up_.get('read_upright') or []))):
                why[:] = [w_ for w_ in why if not any(k in w_ for k in LEVEL_ONLY_DOUBTS)]
                result['upright']['verdict'] = 'GOOD'
    elif (print_rule_tilt is None and not confirmed_faint_tracks and not fixed_opencv_turn and disc and fmt.startswith('cd')
          and img is not None and decision.get('rotate') is None):
        # Orientation not certain (text not clearly read), but two equal printed dots with parallel edges do give the
        # horizontal axis (GF CDX cd; owner, 2 Dec). Level only (at most 45 degrees, never turn over); the doubt about
        # the orientation remains.
        flat_ = img
        if img.ndim == 3 and img.shape[2] == 4:
            a_ = img[:, :, 3:4] / 255.0
            flat_ = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
        tilt = marked_frame_tilt(flat_)
        if tilt:
            hh, ww = img.shape[:2]
            Rm = cv2.getRotationMatrix2D((ww / 2, hh / 2), -tilt, 1.0)
            img = cv2.warpAffine(img, Rm, (ww, hh), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
            result['applied'] = (result.get('applied', '') + f' label levelled on two print marks confirmed by parallel artwork edges ({tilt:+.1f}°)').strip()
            result.setdefault('upright', {})['text_tilt_deg'] = tilt
    # Hard-to-read text (owner, 3 Dec: 'the number is readable, so upright'; 'can it not zoom in?'): only if the
    # orientation is not known yet. Card: a number of this release between printed lines. CD: artist and title in an
    # arc.
    if (not fixed_opencv_turn and fmt.startswith('cd') and img is not None and a.discogs and decision.get('rotate') is None
            and any(w_.startswith('which way is up: no text') or (disc and _R.TESSERACT_CD and 'no track rows could be levelled' in w_)
                    for w_ in why)):
        import scan_cd_read
        flat_ = img
        if img.ndim == 3 and img.shape[2] == 4:
            a_ = img[:, :, 3:4] / 255.0
            flat_ = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
        try:
            rel_ = release_data(a.discogs) or {}
            if disc:
                got = scan_cd_read.arc_turn(flat_, [re.sub(r'\s*\(\d+\)$', '', x['name']) for x in rel_.get('artists', [])] + [rel_.get('title') or ''])
            else:
                got = scan_cd_read.number_turn(flat_, [i.get('value', '') for i in rel_.get('identifiers', []) if i.get('type') == 'Barcode']
                                                + [l.get('catno') or '' for l in rel_.get('labels', [])])
        except Exception as e:                             # reading failed: the doubt simply remains
            got = None; print(f'difficult text: {e}', file=sys.stderr, flush=True)
        if got:
            deg_ = float(got[0]); q_ = int(round(deg_ / 90.0) * 90) % 360
            if not disc or ((not opencv_kind or not _R.TESSERACT_CD) and abs((deg_ - q_ + 180) % 360 - 180) <= 3):
                img = cv2.rotate(img, ROTATE[q_]) if q_ else img
                deg_ = q_
            else:
                hh, ww = img.shape[:2]
                img = cv2.warpAffine(img, cv2.getRotationMatrix2D((ww / 2, hh / 2), -deg_, 1.0), (ww, hh), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
            read_ = got[1] if isinstance(got[1], list) else [got[1]]
            why[:] = [w_ for w_ in why if not w_.startswith('which way is up')]
            if opencv_kind and disc and _R.TESSERACT_CD:
                previous = result.get('upright') or {}
                deg_ = (deg_ + (previous.get('rotate_clockwise') or 0) + (previous.get('text_tilt_deg') or 0)) % 360
                result['upright'] = {'rotate_clockwise': deg_, 'verdict': 'GOOD', 'read_upright': read_}
            else:
                result['upright'] = dict(result.get('upright') or {}, rotate_clockwise=deg_, verdict='GOOD', read_upright=read_)
            result['applied'] = (result.get('applied', '') + (' upright from the artist and title printed in an arc' if disc
                                 else f' upright from the release number {read_[0]}')).strip()
    # level the card on its text lines (owner, 2 Dec: inserts 0.4 degrees skewed)
    recovered_legacy_turn = None
    if (disc and fmt.startswith('cd') and not fixed_opencv_turn and decision.get('rotate') is None
            and (result.get('upright') or {}).get('verdict') == 'DOUBT'
            and any('no track rows could be levelled' in note for note in why)):
        from scan_upright import dark_disc_text_turn, printed_tracklist_turn
        base = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        recovered = dark_disc_text_turn(base) if base is not None else None
        evidence = 'parallel text on a shadow-enhanced preview'
        if recovered is None and base is not None and _R.TESSERACT_CD and a.discogs:
            tracks = (release_data(a.discogs) or {}).get('tracklist', [])
            recovered = printed_tracklist_turn(base, tracks)
            evidence = 'consecutive numbered tracks with playing times on parallel baselines'
        if recovered is not None:
            angle, read = recovered
            if not opencv_kind:
                recovered_legacy_turn = angle
            result['upright'] = {'verdict': 'GOOD', 'rotate_clockwise': angle,
                                 'read_upright': read + [evidence]}
            why[:] = [note for note in why if 'no track rows could be levelled' not in note]
            result['applied'] = (result.get('applied', '') + f' upright from {evidence}').strip()
    current_upright = result['upright']
    weak_text_turn = (current_upright.get('verdict') != 'GOOD'
                      or 'level: none' in (current_upright.get('read_upright') or []))
    photo_turn = any(line.startswith('Discogs photo (') and line.endswith('this release)')
                     for line in current_upright.get('read_upright') or [])
    if (opencv_kind == 'disc' and not fixed_opencv_turn and fmt.startswith('cd')
            and (weak_text_turn or photo_turn)):
        native = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        recovered = _R.oblique_disc_text_turn(native) if native is not None else None
        if recovered is not None:
            angle, read = recovered
            previous = ((current_upright.get('rotate_clockwise') or 0)
                        + (current_upright.get('text_tilt_deg') or 0))
            if weak_text_turn or abs((angle - previous + 180) % 360 - 180) <= 3:
                result['upright'] = {'verdict': 'GOOD', 'rotate_clockwise': angle,
                                     'read_upright': read}
                why[:] = [note for note in why if not note.startswith('which way is up:')]
                result['applied'] = 'OpenCV cut: disc upright from verified parallel printed text'
    if opencv_kind and not fixed_opencv_turn:
        # Keep the crop's native pixels. The orientation pipeline's intermediate
        # renders are used to read text and measure tilt only.
        upright = result['upright']
        turn = ((upright.get('rotate_clockwise') or 0) + (upright.get('text_tilt_deg') or 0)) % 360
        base = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        if turn in (0, *ROTATE):
            img = cv2.rotate(base, ROTATE[turn]) if turn else base
        elif disc:
            img = scan_cd_opencv.rotate_disc(base, turn)
            if upright.get('verdict') == 'GOOD' and '(contrast enhanced)' in result.get('applied', ''):
                residual = confirmed_disc_baseline_tilt(img)
                if residual:
                    upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + residual, 2)
                    img = scan_cd_opencv.rotate_disc(base, (turn + residual) % 360)
                    result['applied'] += f'; confirmed printed baselines ({residual:+.2f}°)'
        if (print_rule_tilt is None and disc and upright.get('verdict') == 'GOOD'
                and any(line.startswith(('Discogs photo (', 'local reference photo (')) for line in (upright.get('read_upright') or []))):
            from scan_disc_baseline import dark_print_projection_tilt
            residual = dark_photo_baseline_tilt(img) or dark_print_projection_tilt(img)
            if residual:
                upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + residual, 2)
                img = scan_cd_opencv.rotate_disc(base, (turn + residual) % 360)
                result['applied'] += f'; confirmed parallel print edges ({residual:+.2f}°)'
    if (opencv_kind == 'cardsleeve' and a.part == 'back' and not fixed_opencv_turn
            and decision.get('rotate') is None and result['upright'].get('verdict') == 'GOOD'):
        img, tilt = level_cardsleeve_back(img)
        if tilt:
            result['upright']['card_tilt_deg'] = tilt
            result['applied'] = (result.get('applied', '') + f' card levelled on parallel printed text ({tilt:+.2f}°)').strip()
    if not opencv_kind and not disc and fmt.startswith('cd') and img is not None and decision.get('rotate') is None and \
            (result.get('upright') or {}).get('verdict') == 'GOOD':
        flat_ = img
        if img.ndim == 3 and img.shape[2] == 4:
            a_ = img[:, :, 3:4] / 255.0
            flat_ = (img[:, :, :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
        img2, ctilt = level_card(img, text_rows(flat_))
        if ctilt:
            img = img2
            result['upright']['card_tilt_deg'] = ctilt
            result['applied'] = (result.get('applied', '') + f' card levelled on its text lines ({ctilt:+.1f}°)').strip()
        else:
            img2, ftilt = level_on_frame(img)
            if ftilt:
                img = img2
                result['upright']['card_tilt_deg'] = ftilt
                result['applied'] = (result.get('applied', '') + f' card levelled on the straight lines of its print ({ftilt:+.2f}°)').strip()
    if not opencv_kind and disc and isinstance(facts, dict) and img is not None:
        img = finish_legacy_disc_crop(img, facts, dpi, fmt.startswith('cd'))
        if fmt.startswith('cd') and facts.get('stack_ring') == 'kept':
            # The legacy route can deliberately expose a larger transparent hub.
            result['cd_spindle_check'] = dict(
                diameter_mm=facts.get('hole_diameter_mm') if facts.get('hole_on_wall') else HOLE_CUT_MM,
                remove_stack_ring=os.environ.get('SLEEVE_CD_STACK_RING') == 'remove')
    if legacy_photo_rotation is not None:
        original, turn = legacy_photo_rotation

        def render_legacy_disc(angle):
            hh, ww = original.shape[:2]
            matrix = cv2.getRotationMatrix2D((ww / 2, hh / 2), -angle, 1.0)
            rotated = cv2.warpAffine(original, matrix, (ww, hh), flags=cv2.INTER_CUBIC,
                                     borderValue=(0, 0, 0, 0))
            return finish_legacy_disc_crop(rotated, facts, dpi, True)

        if not result['upright'].get('text_tilt_deg'):
            residual = dark_photo_baseline_tilt(img)
            if residual:
                img = render_legacy_disc(turn + residual)
                result['applied'] += f'; confirmed parallel print edges ({residual:+.2f}°)'
            if result['upright'].get('verdict') == 'GOOD' and not why:
                fine = parallel_print_frames_tilt(img)
                if fine:
                    residual = round(residual + fine, 2)
                    img = render_legacy_disc(turn + residual)
                    result['applied'] += f'; fine alignment of straight print ({fine:+.2f}°)'
            if residual:
                check_rotation = turn + residual
                result['upright']['text_tilt_deg'] = residual
        if decision.get('rotate') is None and decision.get('crop') != 'keep':
            corrected = correct_photo_cd_track_angle(img, result, a.discogs, render_legacy_disc)
            if corrected is not None:
                img = corrected
    if recovered_legacy_turn is not None:
        from scan_cd_opencv import rotate_disc
        img = rotate_disc(img, recovered_legacy_turn)
        check_rotation = recovered_legacy_turn
    # side on the label (fact) against the slot
    if disc and fact_part.startswith('side'):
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
    check_trim_left = check_trim_top = 0
    if (fmt == 'vinyl' and fact_part == 'insert' and img is not None
            and not already and not facts.get('already_cut') and decision.get('crop') != 'keep'):
        _, proposed_cut = SF.trim_white_insert_sides(img, dpi / 25.4)
        print_boxes = []
        if any(proposed_cut):
            import scan_upright as _margin_text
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
    if (fmt == 'vinyl' and a.part == 'front' and img is not None
            and not already and not facts.get('already_cut') and decision.get('crop') != 'keep'
            and os.environ.get('SLEEVE_COVER_SIDE_SHADOW', '1') == '1'):
        img, side_cut = SF.trim_cover_sides(img, dpi / 25.4)
        check_trim_left += side_cut[0]
        if any(side_cut):
            result['cover_side_trimmed_px'] = list(side_cut)
            result['applied'] = (result.get('applied', '') + ' trimmed measured strips along the cover sides').strip()
    if (fmt == 'vinyl' and a.part in ('front', 'back') and img is not None and img.ndim == 3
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
            if check is not None:
                result['final_source_check'] = check
                if check.get('details'):
                    result['seamDetails'] = check['details']
        except (OSError, ValueError, KeyError, IndexError, TypeError, cv2.error) as error:
            result['final_source_check'] = {'unavailable': str(error)}
    if opencv_kind == 'disc' and img is not None:
        from cd_uitsnijden import trim_dark_outer_line, trim_light_outer_line, trim_pale_arc_on_colour
        trimmed = trim_dark_outer_line(img, dpi)
        upright = result['upright']
        if (not fixed_opencv_turn and _R.TESSERACT_CD and upright.get('verdict') == 'GOOD'
                and any(line.startswith('Discogs photo (') and line.endswith('other versions)')
                        for line in (upright.get('read_upright') or []))):
            correction, conflict = check_other_pressing_angle(img, dpi, words)
            if correction is not None:
                upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + correction, 2)
                total = (upright.get('rotate_clockwise') or 0) + upright['text_tilt_deg']
                img = scan_cd_opencv.rotate_disc(base, total % 360)
                trimmed = trim_dark_outer_line(img, dpi)
                result['applied'] += f'; photo angle corrected from print ({correction:+.2f}°)'
            elif conflict:
                upright['verdict'] = 'DOUBT'
                why.append('which way is up: the photo angle conflicts with the rectangular frame on the disc')
        if (print_rule_tilt is None and not confirmed_faint_tracks and not fixed_opencv_turn
                and upright.get('verdict') == 'GOOD' and not why):
            from scan_disc_baseline import photo_title_baseline, photo_track_baseline, printed_baseline
            photo_aligned = any(line.startswith(('Discogs photo (', 'local reference photo (')) for line in (upright.get('read_upright') or []))
            printed = printed_baseline(img, words, allow_title=photo_aligned)
            if printed is None and photo_aligned:
                from scan_disc_baseline import faint_track_turn
                dark_tracks = faint_track_turn(img, words, photo_aligned=True)
                printed = dark_tracks[0] if dark_tracks is not None else photo_track_baseline(img, words)
            residual = (printed if printed is not None else
                        confirmed_disc_baseline_tilt(img, fine=True) or parallel_print_frames_tilt(img)
                        or confirmed_disc_baseline_tilt(img, fine=True, contrast=True))
            measured_separately = False
            if printed is not None and abs(printed) < .35:
                residual = 0.0
            if (printed is None and not residual and a.format == 'cd-slimjewel'
                    and any(line.startswith('level: largest text:') for line in (upright.get('read_upright') or []))):
                residual = separated_print_tilt(img)
                measured_separately = bool(residual)
            if printed is None and not residual and 'artist and title printed in an arc' in result.get('applied', ''):
                residual = metallic_frame_tilt(img)
            if printed is None and not residual and photo_aligned:
                # The photo can be coarse or tilted, even for this pressing.
                # The full release title and two independent print baselines
                # can resolve a larger error than the fine-adjustment pass.
                printed = photo_title_baseline(img, words)
                residual = printed
            if residual:
                upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + residual, 2)
                total = ((upright.get('rotate_clockwise') or 0) + upright['text_tilt_deg']) % 360
                if img is base and trimmed:
                    # At zero degrees the edge trim modified the original in place.
                    base = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
                if total in (0, *ROTATE):
                    img = cv2.rotate(base, ROTATE[total]) if total else base
                else:
                    img = scan_cd_opencv.rotate_disc(base, total)
                trimmed = trim_dark_outer_line(img, dpi)
                method = 'straight print above and below the hub' if measured_separately else 'fine alignment of straight print'
                if printed is not None:
                    method = 'levelled the confirmed printed text'
                result['applied'] += f'; {method} ({residual:+.2f}°)'
        if (fmt == 'cd-cardsleeve' and not fixed_opencv_turn and upright.get('verdict') == 'GOOD'
                and any(line.startswith(('Discogs photo (', 'local reference photo ('))
                        for line in upright.get('read_upright') or [])):
            residual = _R.disc_print_level(img)
            if residual is not None and 4.1 <= abs(residual) <= 9.5:
                total = (upright.get('rotate_clockwise') or 0) + (upright.get('text_tilt_deg') or 0) + residual
                original = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if img is base and trimmed else base
                candidate = scan_cd_opencv.rotate_disc(original, total % 360)
                check = _R.disc_print_level(candidate)
                if check is not None and abs(check) <= .35:
                    img = candidate
                    upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + residual, 2)
                    trimmed = trim_dark_outer_line(img, dpi)
                    result['applied'] += f'; confirmed level using parallel lines of print ({residual:+.2f}°)'
        if (result_fmt in ('cd-maxi', 'cd-maxi-inside') and not fixed_opencv_turn
                and _R.TESSERACT_CD and a.discogs and not confirmed_faint_tracks):
            from scan_disc_baseline import numbered_print_turn
            unknown = upright.get('verdict') == 'DOUBT'
            photo = any(row.startswith(('Discogs photo (', 'local reference photo ('))
                        for row in upright.get('read_upright', []))
            if unknown or photo:
                try:
                    measured = numbered_print_turn(img, (release_data(a.discogs) or {}).get('tracklist', []),
                                                   unknown_direction=unknown)
                except (ValueError, cv2.error, OSError):
                    measured = None
                if measured and (unknown or 2.5 <= abs(measured[0]) <= 9):
                    residual, rows = measured
                    total = (upright.get('rotate_clockwise',0) + (upright.get('text_tilt_deg') or 0) + residual) % 360
                    original = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if img is base and trimmed else base
                    img = scan_cd_opencv.rotate_disc(original, total)
                    new = dict(rotate_clockwise=round(total,2), text_tilt_deg=0., verdict='GOOD',
                               read_upright=rows)
                    result['upright'] = upright = new
                    why = [reason for reason in why if not reason.startswith('which way is up:')]
                    result['applied'] += '; orientation confirmed by numbered printed tracks'
                    trimmed = trim_dark_outer_line(img, dpi)
        if (fmt.startswith('cd') and not fixed_opencv_turn and decision.get('rotate') is None
                and decision.get('crop') != 'keep'):
            def render_photo_disc(angle):
                original = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if img is base and trimmed else base
                return scan_cd_opencv.rotate_disc(original, angle) if original is not None else None

            corrected = correct_photo_cd_track_angle(img, result, a.discogs, render_photo_disc)
            if corrected is None and (fmt in ('cd-maxi', 'cd-maxi-inside')
                                      or result_fmt in ('cd-maxi', 'cd-maxi-inside')):
                corrected = correct_cd_on_print(img, result, dpi, render_photo_disc)
            if corrected is not None:
                img = corrected
                trimmed = trim_dark_outer_line(img, dpi)
        if ('cd-cardsleeve' in (fmt, result_fmt) and not fixed_opencv_turn
                and upright.get('verdict') == 'GOOD' and not why
                and decision.get('rotate') is None and decision.get('crop') != 'keep'):
            turn = (upright.get('rotate_clockwise') or 0) + (upright.get('text_tilt_deg') or 0)

            def render_levelled_disc(delta):
                original = cv2.imread(crop, cv2.IMREAD_UNCHANGED) if img is base and trimmed else base
                return scan_cd_opencv.rotate_disc(original, (turn + delta) % 360) if original is not None else None

            refined = refine_rendered_cd_print(img, render_levelled_disc)
            if refined is not None:
                img, correction, residual, rows = refined
                upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + correction, 2)
                result['verified_print_angle'] = {'basis': 'parallel printed rows', 'rows': rows,
                                                  'correction_deg': correction, 'residual_deg': round(residual, 3)}
                result['applied'] += f'; final print baseline verified ({correction:+.2f}°)'
                trimmed = trim_dark_outer_line(img, dpi)
            elif not result.get('verified_print_angle'):
                # A photo gives the reading direction, while the last few degrees
                # need agreement between several separately measured printed rows.
                checked = correct_cd_on_print(
                    img, result, dpi, lambda angle: render_levelled_disc(angle - turn), cardsleeve=True)
                if checked is not None:
                    img = checked
                    trimmed = trim_dark_outer_line(img, dpi)
                elif (a.discogs and not result.get('verified_print_angle') and any(
                        row.startswith('Discogs photo (') and 'this release' in row
                        for row in upright.get('read_upright', []))):
                    from scan_disc_text_recovery import refine_photo_credit_angle

                    checked_credits = refine_photo_credit_angle(img, render_levelled_disc)
                    if checked_credits is not None:
                        img, correction, residual = checked_credits
                        upright['text_tilt_deg'] = round((upright.get('text_tilt_deg') or 0) + correction, 2)
                        result['verified_print_angle'] = {'basis': 'parallel printed credits',
                                                          'correction_deg': round(correction, 3),
                                                          'residual_deg': round(residual, 3)}
                        result['applied'] += f'; photo angle corrected on printed credits ({correction:+.2f}°)'
                        trimmed = trim_dark_outer_line(img, dpi)
        if (fmt.startswith('cd') and not fixed_opencv_turn and decision.get('rotate') is None
                and decision.get('crop') != 'keep' and not result.get('verified_print_angle')
                and any(line == 'level: none' or line.startswith(('local reference photo (', 'Discogs photo ('))
                        for line in (upright.get('read_upright') or []))):
            from scan_disc_baseline import recover_rule_turn
            check_photo = 'level: none' not in upright['read_upright']
            current = (upright.get('rotate_clockwise') or 0) + (upright.get('text_tilt_deg') or 0)
            recovered = recover_rule_turn(img, lambda delta: render_photo_disc((current + delta) % 360),
                                          check_photo=check_photo)
            if recovered is not None:
                img, correction, count, residual, words = recovered
                upright.update(rotate_clockwise=round((current+correction) % 360, 3),
                               text_tilt_deg=0., verdict='GOOD',
                               read_upright=[f'level: {count} parallel rules and {words} readable rows'])
                result['verified_print_angle'] = dict(basis='parallel rules and readable text',
                    rows=count, correction_deg=correction, residual_deg=round(residual, 3))
                why[:] = [reason for reason in why if not reason.startswith('which way is up:')]
                result['applied'] += f'; aligned on verified printed rules ({correction:+.3f}°)'
                if abs(correction) >= .15:
                    trimmed = trim_dark_outer_line(img, dpi)
            elif not check_photo:
                upright['verdict'] = 'DOUBT'
                why.append('which way is up: no reliable printed baseline or reading direction')
        if trimmed:
            result['applied'] = (result.get('applied', '') + ' trimmed a measured dark outer line').strip()
        light_trim = trim_light_outer_line(img, dpi) if not trimmed else 0
        if light_trim:
            result['light_outer_rim_trimmed_px'] = light_trim
            message = 'trimmed a measured light outer line, with a separate arc of print'
            result['applied'] = (result.get('applied', '') + ' ' + message).strip()
        elif decision.get('crop') != 'keep':
            arc_trim = trim_pale_arc_on_colour(img, dpi)
            if arc_trim:
                result['light_outer_rim_trimmed_px'] = arc_trim
                result['applied'] += '; trimmed a source-colour-confirmed pale rim arc'
        if (fmt in ('cd-digipak', 'cd-digisleeve') and len(a.scans) == 1
                and decision.get('crop') != 'keep'):
            from cd_uitsnijden import trim_neutral_rim_on_dark_print

            arc_trim = trim_neutral_rim_on_dark_print(img, a.scans[0], dpi)
            if arc_trim:
                result['source_neutral_outer_arc_trimmed_px'] = arc_trim
                result['applied'] += ' trimmed the narrow plastic arc confirmed in the raw scan'
    if (disc and not opencv_kind and result_fmt in ('cd-maxi', 'cd-maxi-inside')
            and a.discogs and _R.TESSERACT_CD and decision.get('rotate') is None
            and decision.get('crop') != 'keep' and result['upright'].get('verdict') == 'DOUBT'
            and img is not None and img.ndim == 3 and img.shape[2] == 4):
        from scan_cd_opencv import rotate_disc
        from scan_disc_baseline import numbered_print_turn

        try:
            measured = numbered_print_turn(img, (release_data(a.discogs) or {}).get('tracklist', []),
                                           unknown_direction=True)
        except (ValueError, cv2.error, OSError):
            measured = None
        if measured:
            residual, rows = measured
            direction = result['upright']
            total = ((check_rotation or 0) + residual) % 360
            img = rotate_disc(img, residual % 360)
            direction.update(rotate_clockwise=round(total,2), text_tilt_deg=0., verdict='GOOD', read_upright=rows)
            why = [reason for reason in why if not reason.startswith('which way is up:')]
            result['applied'] = (result.get('applied') or '') + ' orientation confirmed by numbered printed tracks'
    if (disc and fmt == 'cd-cardsleeve' and a.discogs and not fixed_opencv_turn
            and decision.get('rotate') is None
            and any(line.startswith('level: largest text:') or line == 'level: none'
                    for line in result['upright'].get('read_upright') or [])):
        try:
            labels = (release_data(a.discogs) or {}).get('labels', [])
            label_number = _R.label_number_half_turn(img, [label.get('catno') or '' for label in labels])
        except (OSError, ValueError, cv2.error) as error:
            print(f'CD catalogue number direction check unavailable: {error}', file=sys.stderr)
        else:
            if label_number:
                img = cv2.rotate(img, cv2.ROTATE_180)
                orientation = result['upright']
                orientation['rotate_clockwise'] = ((orientation.get('rotate_clockwise') or 0) + 180) % 360
                orientation['read_upright'] = [f'printed catalogue number {label_number}']
                orientation['verdict'] = 'GOOD'
                why[:] = [note for note in why if not note.startswith('which way is up:')]
                result['applied'] = (result.get('applied', '') + '; confirmed direction from the printed catalogue number').strip()
                residual = _R.label_frame_level(img, rect_tilt(img[:, :, :3], dpi/25.4)) if dpi else 0.
                if residual:
                    img = scan_cd_opencv.rotate_disc(img, residual)
                    orientation['text_tilt_deg'] = round((orientation.get('text_tilt_deg') or 0) + residual, 2)
                    result['applied'] += f'; levelled on parallel lines of print ({residual:+.2f}°)'
    measured_cd_circle = (disc and fmt.startswith('cd') and not opencv_kind
                          and facts.get('verdict') == 'GOOD' and bool(facts.get('cut_circle_px')))
    if ((opencv_kind == 'disc' or measured_cd_circle) and result['upright'].get('verdict') == 'DOUBT'
            and not fixed_opencv_turn and a.discogs and decision.get('rotate') is None
            and not a.local_photo and decision.get('crop') != 'keep'
            and any(note.startswith('which way is up:') for note in why)):
        from scan_disc_text_recovery import recover_print_orientation

        step('checking printed CD rows at closer range')
        original = cv2.imread(crop, cv2.IMREAD_UNCHANGED)
        print_failure = None
        try:
            recovered, print_failure = recover_print_orientation(original, release_data(a.discogs) or {})
        except (OSError, ValueError, cv2.error) as error:
            print(f'Printed CD row check unavailable: {error}', file=sys.stderr)
            recovered = None
        backend = 'OpenCV cut: disc' if opencv_kind == 'disc' else 'Measured disc crop'
        if recovered is not None:
            img, angle, basis, residual = recovered
            result['upright'] = dict(rotate_clockwise=round(angle, 2), text_tilt_deg=0., verdict='GOOD',
                                     read_upright=[f'confirmed printed CD rows ({basis})'])
            result['verified_print_angle'] = {'basis': basis, 'residual_deg': round(residual, 3)}
            why = [note for note in why if not note.startswith('which way is up:')]
            result['applied'] = f'{backend}, orientation confirmed by a focused print check'
        elif original is not None:
            img = original
            result['upright'].update(rotate_clockwise=0, text_tilt_deg=0.)
            result['applied'] = f'{backend} in its original orientation for review'
            if print_failure:
                why = [note for note in why if not note.startswith('which way is up:')]
                why.append(f'which way is up: {print_failure}')
        if opencv_kind == 'disc' and (recovered is not None or original is not None):
            result.pop('light_outer_rim_trimmed_px', None)
            result.pop('source_neutral_outer_arc_trimmed_px', None)
            if trim_dark_outer_line(img, dpi):
                result['applied'] += ' trimmed a measured dark outer line'
            else:
                trimmed = trim_light_outer_line(img, dpi) or trim_pale_arc_on_colour(img, dpi)
                if trimmed:
                    result['light_outer_rim_trimmed_px'] = trimmed
                    result['applied'] += ' trimmed a measured light outer line, with a separate arc of print'
            if fmt in ('cd-digipak', 'cd-digisleeve') and len(a.scans) == 1:
                from cd_uitsnijden import trim_neutral_rim_on_dark_print

                trimmed = trim_neutral_rim_on_dark_print(img, a.scans[0], dpi)
                if trimmed:
                    result['source_neutral_outer_arc_trimmed_px'] = trimmed
                    result['applied'] += ' trimmed the narrow plastic arc confirmed in the raw scan'
    if os.environ.get('SLEEVE_MAXI_EDGE_AUDIT') == '1' and maxi_geometry and opencv_kind in ('maxi front (open fold)', 'maxi insert (open fold)'):
        from scan_cd_maxi_edge import audit_open_leaf
        from scan_final_check import quarter_turn_matrix
        try:
            turn = int(decision.get('rotate') or 0)
            restored = cv2.rotate(img, ROTATE[(-turn) % 360]) if turn else img
            audit = {'status': 'unmeasured', 'reason': 'final output does not match the recorded crop'}
            if restored.shape[1::-1] == maxi_geometry['size'] and restored.ndim == 3 and restored.shape[2] == 4:
                source = cv2.imread(a.scans[0], cv2.IMREAD_UNCHANGED)
                if source is not None:
                    matrix = maxi_geometry['matrix']
                    audit = audit_open_leaf(source, matrix, restored[:, :, 3], dpi / 25.4, a.part == 'front')
                    audit['source_to_output'] = (quarter_turn_matrix(restored.shape, turn) @ matrix).tolist()
                    if 'side' in audit:
                        audit['side'] = ('left', 'top', 'right', 'bottom')[turn // 90]
            result['maxi_edge_audit'] = audit
        except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
            result['maxi_edge_audit'] = {'status': 'unmeasured', 'reason': str(error)}

    if why and decision.get('crop') == 'keep':
        result['applied'] = (result.get('applied', '') + ' kept as it is').strip()
        why = []                                           # your decision 'leave as is' = done
    if why:
        result['verdict'] = 'DOUBT'; result['why'] = why; result['choices'] = choices_for(why)
        if any(w.startswith('not scanned:') for w in why):
            result['verdict'] = 'FAILED'                     # a piece is missing on the scans: scan again
        if any(w.startswith('which way is up') for w in why):
            if opencv_kind:
                result['choices'] = ['rotate0', 'rotate90', 'rotate180', 'rotate270']
            else:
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
    occ = max(1, a.occurrence or 1)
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
    maxi_formats = ('cd-maxi', 'cd-maxi-inside', 'cd-foldout')
    maxi_paper = fmt in maxi_formats or result_fmt in maxi_formats or (opencv_kind or '').startswith('maxi ')
    if (maxi_paper and not separate_maxi and fact_part in ('front', 'insert', 'inside', 'outside') and decision.get('crop') != 'keep'
            and len(compact_maxi_geometry.get('native_shoulders', [])) != 2):
        from scan_maxi_geometry import fit_edge_geometry
        try:
            # Flap recovery restores the original end, not the location of
            # the die-cut shoulders. Keep the notch fitter's original frame
            # and splice the measured extension back on its straight ledge.
            extension = compact_maxi_geometry.get('flap_extension', 0)
            if (img.shape[:2] != compact_maxi_geometry.get('size')
                    or (result.get('upright') or {}).get('rotate_clockwise') not in (0, None)
                    or decision.get('rotate') not in (0, None)):
                extension = 0
            left_flap = compact_maxi_geometry.get('flap_side') == 'left'
            body = img[:, extension:] if left_flap else img[:, :img.shape[1]-extension]
            fitted, geometry_notes = fit_edge_geometry(
                body, a.scans, dpi, check_fold=opencv_kind == 'maxi insert (open fold)',
                panel_part=fact_part in ('front', 'insert') and (result_fmt == 'cd-maxi' or fmt == 'cd-maxi'),
                expected_fold={'maxi front (open fold)': 'right', 'maxi insert (open fold)': 'left'}.get(opencv_kind),
                worn_fold_trim=maxi_geometry.get('worn_fold_trim_px', 0))
            if not extension:
                img = fitted
            elif fitted.shape == body.shape:
                if left_flap:
                    img = np.concatenate((img[:, :extension], fitted), axis=1)
                else:
                    img = np.concatenate((fitted, img[:, -extension:]), axis=1)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'Maxi source geometry unavailable: {error}', file=sys.stderr)
        else:
            if geometry_notes:
                result['maxi_source_geometry'] = geometry_notes
                for note in geometry_notes:
                    if note.get('kind') != 'panel_fold' or note['status'] not in ('conflict', 'unmeasured'):
                        continue
                    if note['status'] == 'unmeasured' and any(
                            other.get('kind') == 'fold' and other['side'] == note['side'] for other in geometry_notes):
                        continue
                    result['why'].append(f"the raw scan does not uniquely confirm the {note['side']} panel fold")
                    if result['verdict'] == 'GOOD':
                        result['verdict'] = 'DOUBT'
                        if 'keep' not in result['choices']:
                            result['choices'].append('keep')
    if opencv_kind == 'cardsleeve' and decision.get('crop') != 'keep':
        from kartonnen_single import remove_white_backing
        try:
            img, backing = remove_white_backing(img, a.scans[0], dpi)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD white backing check unavailable: {error}', file=sys.stderr)
        else:
            if backing:
                result['paper_source_backing'] = backing
                result['applied'] = (result.get('applied', '') + ' removed white backing confirmed at both source corners').strip()
    if opencv_kind == 'cardsleeve' and decision.get('crop') != 'keep':
        from kartonnen_single import remove_coloured_backing
        try:
            img, backing = remove_coloured_backing(img, a.scans[0], dpi)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD coloured backing check unavailable: {error}', file=sys.stderr)
        else:
            if backing:
                result['paper_source_coloured_backing'] = backing
                result['applied'] = (result.get('applied', '') + ' removed coloured backing confirmed in the raw scan').strip()
    straight_cd_paper = result_fmt in ('cd', 'cd-cardsleeve', 'cd-slimjewel', 'cd-digipak')
    if ((maxi_paper or straight_cd_paper) and not separate_maxi and not (opencv_kind or '').startswith('digipak panel')
            and fact_part in ('front', 'back', 'insert', 'inside', 'outside')
            and len(a.scans) == 1 and (opencv_kind or not facts.get('already_cut'))
            and decision.get('crop') != 'keep'):
        from scan_maxi_final import trim_confirmed_shadows
        try:
            img, shadow_notes = trim_confirmed_shadows(
                img, a.scans[0], dpi, coloured_backing=opencv_kind == 'cardsleeve' and fact_part == 'front')
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD source shadow check unavailable: {error}', file=sys.stderr)
        else:
            if shadow_notes:
                result['paper_source_shadows'] = shadow_notes
                result['applied'] = (result.get('applied', '') + ' trimmed source-confirmed edge shadow').strip()
    if opencv_kind == 'cardsleeve' and decision.get('crop') != 'keep':
        from kartonnen_single import remove_shaded_scan_backing
        try:
            img, backing = remove_shaded_scan_backing(img, a.scans[0], dpi)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD shaded backing check unavailable: {error}', file=sys.stderr)
        else:
            if backing:
                result['paper_source_shaded_backing'] = backing
                result['applied'] = (result.get('applied', '') + ' removed shaded backing confirmed at the printed edge').strip()
    if opencv_kind == 'cardsleeve' and fact_part == 'back' and decision.get('crop') != 'keep':
        from kartonnen_single import remove_card_back_edge
        try:
            img, edge = remove_card_back_edge(img, a.scans[0], dpi)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD cardboard edge check unavailable: {error}', file=sys.stderr)
        else:
            if edge:
                result['paper_source_card_edge'] = edge
                result['applied'] += ' trimmed the exposed stock or folded edge measured in the raw scan'
    cardboard_back_adjusted = False
    if ((opencv_kind == 'cardsleeve' or 'cd-cardsleeve' in (fmt, result_fmt)) and fact_part == 'back' and decision.get('crop') != 'keep'
            and len(a.scans) == 1 and img.ndim == 3 and img.shape[2] == 3):
        from kartonnen_single import recover_bottom_card_print
        try:
            img, recovered = recover_bottom_card_print(img, a.scans[0], dpi)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            print(f'CD cardboard print check unavailable: {error}', file=sys.stderr)
        else:
            if recovered:
                cardboard_back_adjusted = True
                result['applied'] = (result.get('applied', '') + ' restored bottom lettering confirmed in the raw scan').strip()
        if (decision.get('rotate') is None and result['upright'].get('verdict') == 'GOOD'
                and not result['upright'].get('card_tilt_deg')):
            img, tilt = level_cardsleeve_back(img, preserve_edges=True)
            if tilt:
                result['upright']['card_tilt_deg'] = tilt
                cardboard_back_adjusted = True
                result['applied'] = (result.get('applied', '') +
                    f' card levelled on parallel printed text with the full edge preserved ({tilt:+.2f}°)').strip()
    if separate_maxi:
        from PIL import Image
        with Image.open(a.scans[0]) as source:
            icc = source.info.get('icc_profile')
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)).save(path, dpi=(dpi, dpi), icc_profile=icc)
    elif opencv_kind or cardboard_back_adjusted:
        scan_cd_opencv.write_png(path,img,dpi)
    else:
        if disc and img.ndim == 3 and img.shape[2] == 4:
            img = img.copy(); img[img[:, :, 3] == 0, :3] = 255                 # same (the edge can be black after straightening)
        cv2.imwrite(path, img)
        try:                                                   # set the dpi in the file
            from PIL import Image
            with Image.open(path) as im:
                im.load(); im.save(path, dpi=(dpi, dpi))
        except Exception:
            pass
    if maxi_paper and fact_part in ('front', 'insert', 'inside', 'outside'):
        from scan_maxi_final import audit_final_png, record_audit
        check_foldout = fact_part == 'outside' and 'cd-foldout' in (fmt, result_fmt)
        try:
            audit = audit_final_png(path, a.scans, dpi, check_foldout=check_foldout,
                                    separate_part=fact_part if separate_maxi else None)
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as error:
            audit = {'status': 'unmeasured', 'reason': str(error)}
            if check_foldout:
                audit['foldout_measured'] = False
            if separate_maxi:
                audit['separate_panel'] = True
        record_audit(result, audit, keep=decision.get('crop') == 'keep')
        if audit.get('separate_panel') and audit['status'] == 'verified':
            result['applied'] += ' · final outline verified against the raw scan'
    result['path'] = path; result['dpi'] = dpi
    if result.get('why_note'):
        result['applied'] = (result.get('applied', '') + ' ' + result['why_note']).strip()
    result['size_mm'] = [round(img.shape[1] / dpi * 25.4, 1), round(img.shape[0] / dpi * 25.4, 1)]
    for f in (raw, raw + '.scans.json', level_raw, level_raw + '.scans.json', edge_raw, edge_raw + '.scans.json', edge_crop, edge_crop + '.facts.json', crop, crop + '.facts.json', up, render_crop):   # clean up intermediate files (1200 dpi: about 1.5 GB)
        if os.path.exists(f):
            os.remove(f)
    note_fast_reading(result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
