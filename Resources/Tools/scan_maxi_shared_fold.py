"""Reconcile two open maxi panels against independent exposures of the same fold."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil

import cv2 as cv
import numpy as np
from PIL import Image

from scan_cd_opencv import write_png
from scan_maxi_final import audit_final_png, registered_plane, source_patch
from scan_review_tiles import features


def xy(matrix, points):
    return cv.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), matrix)[:, 0]


def fit_crease(band, gap, origin, ppm):
    """Fit the relief ridge or trough across the gap, independently in each exposure."""
    light = cv.cvtColor(band, cv.COLOR_RGB2GRAY).astype(np.float32)
    blocks = np.array_split(np.arange(len(light)), 36)
    y = np.array([block.mean()/(len(light)-1) for block in blocks])
    profiles = np.stack([np.median(light[block], axis=0) for block in blocks])
    profiles = cv.GaussianBlur(profiles, (0, 1), max(.65, .045*ppm))
    flank = max(3, round(.38*ppm))
    guard = round(.4*ppm)
    along = np.arange(len(y))
    cols = np.arange(band.shape[1])
    search = (cols >= origin-guard) & (cols <= origin+np.interp(y, [0, 1], gap)[:, None]+guard)
    step = max(1, round(.06*ppm))
    candidates = []
    for sign in (-1, 1):
        a = sign * (profiles-np.roll(profiles, flank, axis=1))
        b = sign * (profiles-np.roll(profiles, -flank, axis=1))
        relief = np.minimum(a, b)
        peak = np.maximum(3., np.max(np.where(search, relief, 0), axis=1))
        for top in np.arange(0, gap[0]+guard, step):
            for bottom in np.arange(0, gap[1]+guard, step):
                if abs(top-bottom) > .8*ppm:
                    continue
                x = np.rint(origin+top+(bottom-top)*y).astype(int)
                strength = relief[along, x]
                hit = (strength >= 2.8) & (strength >= .42*peak)
                if hit.mean() < .62 or min(s.mean() for s in np.array_split(hit, 2)) < .28:
                    continue
                score = np.mean(np.clip(strength/peak, 0, 1)*np.clip(strength/5, 0, 1))
                candidates.append((score, np.array([top, bottom]), sign))
    if not candidates:
        return None
    best, line, sign = max(candidates, key=lambda item: item[0])
    if best < .60 or any(score >= .92*best and max(abs(other-line)) > .30*ppm
                          for score, other, _ in candidates):
        return None
    # A perfectly uniform printed rule on two flat fields is also a ridge.
    x = np.rint(origin+np.interp(y, [0, 1], line)).astype(int)
    faces = [profiles[along, x+i] for i in (-2*flank, -flank, flank, 2*flank)]
    if max(np.ptp(np.percentile(v, [8, 92])) for v in faces) < 12:
        return None
    return line, sign


def print_boundary(band, gap, origin, ppm, crease):
    """Within the physical fold band, locate the line at which the two printed faces meet."""
    smooth = cv.GaussianBlur(band.astype(np.float32), (0, 0), max(.8, .055*ppm))
    light = cv.cvtColor(band, cv.COLOR_RGB2GRAY).astype(np.float32)
    along = np.abs(cv.Sobel(light, -1, 0, 1)/8)
    width = max(2, round(.13*ppm))
    delta = np.roll(smooth, width, axis=1)-np.roll(smooth, -width, axis=1)
    colour_edge = np.linalg.norm(delta, axis=2)/(2*width)
    blocks = np.array_split(np.arange(len(light)), 36)
    y = np.array([block.mean()/(len(light)-1) for block in blocks])
    colour = np.stack([colour_edge[block].mean(axis=0) for block in blocks])
    texture = np.stack([along[block].mean(axis=0) for block in blocks])
    texture = cv.GaussianBlur(texture, (0, 1), max(1., .08*ppm))
    texture = np.abs(np.roll(texture, width, axis=1)-np.roll(texture, -width, axis=1))
    cols = np.arange(band.shape[1])
    limit = np.interp(y, [0, 1], gap)[:, None]+origin
    near_crease = abs(cols-origin-np.interp(y, [0, 1], crease)[:, None]) <= .82*ppm
    search = (cols >= origin) & (cols <= limit) & near_crease
    colour_peak = np.maximum(3., np.max(np.where(search, colour, 0), axis=1))
    texture_peak = np.maximum(.7, np.max(np.where(search, texture, 0), axis=1))
    score = (.68*np.clip(colour/colour_peak[:, None], 0, 1)
             + .32*np.clip(texture/texture_peak[:, None], 0, 1))
    candidates = []
    step = max(1, round(.05*ppm))
    station = np.arange(len(y))
    for top in np.arange(0, gap[0], step):
        for bottom in np.arange(0, gap[1], step):
            line = np.array([top, bottom])
            if max(abs(crease-line)) > .85*ppm or abs(top-bottom) > .8*ppm:
                continue
            x = np.rint(origin+np.interp(y, [0, 1], line)).astype(int)
            strength = score[station, x]
            hits = (strength > .5) & (colour[station, x] > 2.) & (texture[station, x] > .35)
            if hits.mean() >= .65 and min(s.mean() for s in np.array_split(hits, 3)) >= .4:
                candidates.append((strength.mean(), line))
    if not candidates:
        return None
    best, line = max(candidates, key=lambda item: item[0])
    # Lines that pivot by a few pixels at one tip can describe the same
    # finite-width paper-to-ink transition. A second sustained boundary
    # across the measured face is ambiguous even at a smaller separation.
    if any(score >= .94*best and np.median(abs(np.interp(y, [0, 1], other-line))) > .2*ppm
           for score, other in candidates):
        return None
    return line


def margin_evidence(band, origin, gap, boundary, ridge, ppm, part):
    """Distinguish continuing print, a clean existing inset, and ink from the other face."""
    rgb = cv.GaussianBlur(band.astype(np.float32), (0, 0), max(.65, .035*ppm))
    y = np.linspace(0, 1, len(rgb))
    rows = np.arange(len(y))
    direction = 1 if part == 'front' else -1
    old = np.full(len(y), float(origin)) if part == 'front' else origin+np.interp(y, [0, 1], gap)
    target = origin+np.interp(y, [0, 1], boundary)
    crease = origin+np.interp(y, [0, 1], ridge)

    def sample(x):
        return rgb[rows, np.rint(x).astype(int)]

    def light(s):
        return cv.cvtColor(s[:, None, :], cv.COLOR_RGB2GRAY).ravel()

    own = np.median([sample(old-direction*ppm*d) for d in (.16, .25, .36, .48, .60)], axis=0)
    cols = np.arange(rgb.shape[1])
    material = (direction*(cols-old[:, None]) >= 0) & (direction*(crease[:, None]-cols) > .12*ppm)
    print_ink = (np.ptp(rgb, axis=2) > 31) | (cv.cvtColor(rgb, cv.COLOR_RGB2GRAY) < 193)
    if np.any(material) and np.mean((light(own) > 208) & (np.ptp(own, axis=1) < 25)) > .995:
        marks = cv.connectedComponentsWithStats((material & print_ink).astype(np.uint8))[2][1:, cv.CC_STAT_AREA]
        if max(marks, default=0) < max(3, .03*ppm**2):
            return 'blank'

    mid = sample((old+target)/2)
    lip = sample(target-direction*.045*ppm)
    beyond = np.median([sample(target+direction*d*ppm) for d in (.13, .21, .33)], axis=0)
    own_l, mid_l, lip_l, other_l = map(light, (own, mid, lip, beyond))
    intrusion = (own_l-lip_l > 32) & (own_l-other_l > 32) & (mid_l-lip_l > 12)
    if cv.blur(intrusion[:, None].astype(np.float32), (1, max(3, round(ppm)))).max() > .58:
        return 'foreign'
    ink = ((mid_l < 195) | (np.ptp(mid, axis=1) > 32)) & ((own_l < 195) | (np.ptp(own, axis=1) > 32))
    return 'recover' if ink.mean() >= .10 else 'unknown'


def shared_geometry(parts, ppm):
    sizes = {}
    feats = {}
    detector = cv.SIFT_create(nfeatures=4700)
    for part, result in parts.items():
        for key, path in [(part, result['path']), (part+'_raw', result['scans'][0])]:
            with Image.open(path) as im:
                sizes[key] = im.size
                feats[key] = features(im, detector)
    # Three independent registrations form a loop. A repeated logo on a
    # different sheet must not be sufficient for a match at either cut.
    front = registered_plane(feats['front'], feats['front_raw'])
    insert = registered_plane(feats['insert'], feats['insert_raw'])
    direct = registered_plane(feats['front'], feats['insert_raw'])
    cross = registered_plane(feats['insert_raw'], feats['front_raw'])
    if any(m is None for m in (front, insert, direct, cross)):
        return None
    fw, fh = sizes['front']
    iw, ih = sizes['insert']
    if min(fh, ih) < 65*ppm or abs(fh-ih) > 2*ppm:
        return None
    front_edge = [[fw-1, 0], [fw-1, fh-1]]
    insert_edge = [[0, 0], [0, ih-1]]
    to_front = np.linalg.inv(front) @ cross @ insert
    endpoints = xy(to_front, insert_edge)
    if max(abs(endpoints[:, 1]-[0, fh-1])) > .85*ppm:
        return None
    # Check the transformation on both sides and at both ends of the join.
    stations = [[x, y] for x in (fw-8*ppm, fw+8*ppm) for y in (0, fh/2, fh-1)]
    if np.max(np.linalg.norm(xy(front, stations)-xy(cross @ direct, stations), axis=1)) > .17*ppm:
        return None
    insert_check = registered_plane(feats['insert'], feats['front_raw'])
    if insert_check is None or np.max(np.linalg.norm(xy(insert_check, insert_edge)-
            xy(cross @ insert, insert_edge), axis=1)) > .17*ppm:
        return None
    # The source axis across the front must lead into the insert, at the same scale.
    middle = xy(to_front, [[0, ih/2], [iw/3, ih/2]])
    delta = (middle[1]-middle[0])/(iw/3)
    if not (.97 < delta[0] < 1.03 and abs(delta[1]) < .02):
        return None
    gap = np.interp([0, fh-1], endpoints[:, 1], endpoints[:, 0])-(fw-1)
    if min(gap) < .15*ppm or max(gap) > 2.1*ppm:
        return None
    # Re-exports and identical copies of one exposure cannot corroborate it.
    raw_origin = xy(front, front_edge)
    shift = xy(np.linalg.inv(cross), raw_origin) - raw_origin
    if np.max(abs(shift-np.rint(shift.mean(axis=0)))) < .08:
        return None
    pad, margin = round(3.2*ppm), round(2*ppm)
    height = fh-2*margin
    transform = np.float64([[1, 0, fw-1-pad], [0, 1, margin], [0, 0, 1]])
    ridges, edges, bands = [], [], []
    for part, matrix in [('front', front), ('insert', direct)]:
        with Image.open(parts[part]['scans'][0]) as source:
            band = source_patch(source, matrix @ transform, 2*pad+1, height)
        if band is None:
            return None
        fit = fit_crease(band, gap, pad, ppm)
        if fit is None:
            return None
        ridges.append(fit)
        boundary = print_boundary(band, gap, pad, ppm, fit[0])
        if boundary is None:
            return None
        edges.append(boundary)
        bands.append(band)
    if (ridges[0][1] != ridges[1][1] or max(abs(ridges[0][0]-ridges[1][0])) > .16*ppm
            or max(abs(edges[0]-edges[1])) > .16*ppm):
        return None
    line = np.mean(edges, axis=0)
    ridge = np.mean([r[0] for r in ridges], axis=0)
    margins = {}
    for part in parts:
        readings = [margin_evidence(band, pad, gap, line, ridge, ppm, part) for band in bands]
        margins[part] = readings[0] if readings[0] == readings[1] else 'unknown'
    slope = (line[1]-line[0])/(height-1)
    line += [-margin*slope, margin*slope]
    # Coordinates are pixel centres. The single line is a pixel boundary.
    crease = xy(np.linalg.inv(to_front), [[fw-1+line[0], 0], [fw-1+line[1], fh-1]])
    slope = (crease[1, 0]-crease[0, 0])/(crease[1, 1]-crease[0, 1])
    insert_x = crease[0, 0] + (np.array([0, ih-1])-crease[0, 1])*slope
    return dict(front=(line-.5, front), insert=(-.5-insert_x, insert)), gap, margins


def source_pixels(path, plane, width, height):
    source = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if source is None or source.ndim != 3 or source.shape[2] != 3:
        return None
    points = xy(plane, [[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])
    if np.any(points < 2) or np.any(points > np.array(source.shape[1::-1])-3):
        return None
    return cv.warpPerspective(source, plane, (width, height),
                              flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC)


def recover_edge(result, ends, plane, ppm):
    """Copy the measured strip at the original bit depth. Retained pixels stay intact."""
    im = cv.imread(result['path'], cv.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    left = result['part'] == 'insert'
    view = im[:, ::-1] if left else im
    h, w = view.shape[:2]
    reach = round(.9*ppm)
    maximum = np.iinfo(view.dtype).max
    # Only a plain, opaque panel edge can be extended this way. Do not copy
    # an alpha notch, a bevel or a rounded corner into the new strip.
    if np.any(view[:, -reach:, 3] != maximum):
        return None
    if min(ends) < 0 or max(ends) > 1.65*ppm:
        return None
    new_width = int(np.ceil(w+max(ends)))
    start = min(w, new_width)-reach
    direction = -1 if left else 1
    x = w-1-start if left else start
    transform = np.float64([[direction, 0, x], [0, 1, 0], [0, 0, 1]])
    strip = source_pixels(result['scans'][0], plane @ transform, max(w, new_width)-start, h)
    if strip is None or strip.dtype != view.dtype:
        return None
    # Registration at the actual join must agree with the saved artwork,
    # including local brightness and texture. A mismatch leaves DOUBT.
    scale = 255./maximum
    old = view[:, start:w, :3]
    new = strip[:, :w-start]
    sample = lambda patch: cv.GaussianBlur(patch, (0, 0), max(.7, .055*ppm)).astype(np.float32)
    difference = np.abs(sample(old)-sample(new))*scale
    if np.mean(difference) > 4 or max(np.mean(block) for block in np.array_split(difference, 8)) > 8:
        return None
    made = np.empty((h, new_width, 4), dtype=im.dtype)
    keep = min(w, new_width)
    made[:, :keep] = view[:, :keep]
    if new_width > w:
        made[:, w:, :3] = strip[:, w-start:]
        made[:, w:, 3] = maximum
    depth = np.linspace(*ends, h)
    cols = np.arange(start, new_width)
    coverage = np.clip(w+depth[:, None]-cols, 0, 1)
    made[:, start:, 3] = np.minimum(made[:, start:, 3], np.rint(maximum*coverage).astype(im.dtype))
    return np.ascontiguousarray(made[:, ::-1]) if left else made


def reconcile(results):
    """Recheck two provisional open leaves before final results are reported."""
    parts = {r['part']: r for r in results}
    if set(parts) != {'front', 'insert'} or len(results) != 2:
        return []
    notes = {}
    for part, r in parts.items():
        side = 'right' if part == 'front' else 'left'
        pending = [n for n in r.get('maxi_source_geometry', [])
                   if n.get('kind') == 'panel_fold' and n.get('side') == side]
        if (len(pending) != 1 or pending[0]['status'] != 'unmeasured'
                or r.get('verdict') != 'DOUBT' or len(r.get('scans', [])) != 1
                or not r.get('path') or not r.get('dpi')):
            return []
        notes[part] = pending[0]
    fr, ins = parts['front'], parts['insert']
    if (fr['dpi'] != ins['dpi'] or not 150 <= fr['dpi'] <= 1200
            or os.path.samefile(fr['scans'][0], ins['scans'][0])):
        return []
    ppm = fr['dpi']/25.4
    geometry = shared_geometry(parts, ppm)
    if geometry is None:
        return []
    measured, gap, margins = geometry
    with TemporaryDirectory(prefix='.paired-fold-', dir=Path(fr['path']).parent) as tmp:
        folder = Path(tmp)
        updates = {}
        for part, result in parts.items():
            if margins[part] != 'recover':
                continue
            ends, plane = measured[part]
            made = recover_edge(result, ends, plane, ppm)
            if made is None:
                return []
            stage = folder/(part+'.png')
            write_png(str(stage), made, result['dpi'])
            audit = audit_final_png(str(stage), result['scans'], result['dpi'])
            if audit.get('status') == 'contradicted':
                return []
            updates[part] = audit, [round(v/ppm, 1) for v in made.shape[1::-1]]
            # Back up before replacing either panel. A failed second
            # replacement must not leave the first panel silently corrected.
            shutil.copy2(result['path'], folder/(part+'-before.png'))
        done = []
        try:
            for part in updates:
                os.replace(folder/(part+'.png'), parts[part]['path'])
                done.append(part)
        except OSError:
            for part in done:
                os.replace(folder/(part+'-before.png'), parts[part]['path'])
            raise
    for part, result in parts.items():
        reason = f"the raw scan does not uniquely confirm the {notes[part]['side']} panel fold"
        margin = margins[part]
        notes[part].update(sources=[Path(r['scans'][0]).name for r in (fr, ins)],
                           original_gap_mm=np.round(gap/ppm, 3).tolist(), shared_margin=margin)
        if margin in ('foreign', 'unknown'):
            explanation = ('recovery would include ink from the adjoining panel' if margin == 'foreign'
                           else 'the extent of the printed margin is unclear')
            result['why'] = [f'the fold is visible in both raw scans; {explanation}' if why == reason else why
                             for why in result['why']]
            continue
        result['why'] = [why for why in result['why'] if why != reason]
        if not result['why']:
            result.update(verdict='GOOD', choices=[])
        if margin == 'blank':
            notes[part].update(status='shared_blank_inset', edge_change_mm=[0., 0.])
            result['applied'] += '; retained the clean inset verified in both raw scans'
            continue
        notes[part].update(status='shared_fold', edge_change_mm=np.round(measured[part][0]/ppm, 3).tolist())
        result['applied'] += '; recovered print to the fold measured in both raw scans'
        result['maxi_final_edge_audit'], result['size_mm'] = updates[part]
    return list(parts.values())
