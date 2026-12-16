"""Measure the shared fold of an approved CD cover and export its two panels."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image

from scan_cd_sheet import cover_corners
from scan_maxi_final import features, registered_plane, source_patch


def ridge_centres(patch, ppm):
    """Distinguish a gradually shaded crease from a sharp band of printed ink."""
    gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY).astype(np.float32)
    profiles = np.stack([np.mean(rows, axis=0) for rows in np.array_split(gray, 18)])
    near = max(2, round(.10 * ppm))
    middle = max(near + 1, round(.30 * ppm))
    far = max(middle + 1, round(.60 * ppm))
    columns = np.arange(far, gray.shape[1] - far)
    center = profiles[:, columns]
    left = profiles[:, columns - far]
    right = profiles[:, columns + far]
    relief = center - np.maximum(left, right)
    shoulder = np.minimum(center - profiles[:, columns-middle], center - profiles[:, columns+middle])
    near_drop = np.maximum(center - profiles[:, columns-near], center - profiles[:, columns+near])
    rounded = (near_drop >= 1.5) & (near_drop < .62*relief)
    strength = np.where((relief >= 13) & (shoulder >= .25*relief) & rounded, relief, 0)
    return columns, strength


def measured_seam(patch, ppm):
    """Accept one narrow ridge supported through every third of the card."""
    columns, strength = ridge_centres(patch, ppm)
    if not len(columns):
        return None
    y = (np.arange(len(strength)) + .5)/len(strength) - .5
    drifts = np.linspace(-.8*ppm, .8*ppm, 25)
    shifts = np.rint(drifts[:, None]*y).astype(int)
    seeds = columns[(columns >= columns[0] + max(abs(shifts.ravel()))) &
                    (columns <= columns[-1] - max(abs(shifts.ravel())))]
    if not len(seeds):
        return None
    observed = seeds[None, :, None] + shifts[:, None, :] - columns[0]
    scores = strength[np.arange(len(y)), observed] > 0
    support = scores.mean(axis=2)
    good = (support >= .72)
    for section in np.array_split(scores, 3, axis=2):
        good &= section.mean(axis=2) >= .65
    if not good.any():
        return None
    quality = np.where(good, strength[np.arange(len(y)), observed].mean(axis=2), 0)
    drift, index = np.unravel_index(quality.argmax(), quality.shape)
    alternatives = seeds[good.any(axis=0)]
    if np.ptp(alternatives) > .40*ppm or abs(drifts[drift]) > .45*ppm:
        return None
    return int(seeds[index])


def insert_fold_lip(patch, offset, front_left, ppm):
    """Measure a narrow highlight tapering into plain paper on the insert side."""
    if not front_left:
        patch = patch[:, :offset][:, ::-1]
    else:
        patch = patch[:, offset:]
    limit = round(1.0 * ppm)
    inner = round(1.05 * ppm)
    end = round(1.7 * ppm)
    if patch.shape[1] < end or limit < 5:
        return 0
    gray = cv.cvtColor(patch[:, :end], cv.COLOR_RGB2GRAY).astype(np.float32)
    profiles = np.stack([np.median(rows, axis=0) for rows in np.array_split(gray, 18)])
    baseline = np.median(profiles[:, inner:], axis=1)
    relief = profiles - baseline[:, None]
    near = max(3, round(.30 * ppm))
    if (np.max(np.ptp(profiles[:, inner:], axis=1)) > 8 or
            min(np.mean(b) for b in np.array_split(relief[:, :near].max(axis=1) >= 13, 3)) < .83 or
            np.any(abs(relief[:, limit:inner+1]) > 5)):
        return 0
    visible = np.flatnonzero((relief[:, :limit] > 4).any(axis=0))
    if not len(visible):
        return 0
    trim = int(visible[-1]) + 1
    # Printed details confined to the proposed strip veto the trim. A
    # solid colour field that continues into the panel can reach the fold.
    field = patch[:, :end].astype(np.int16)
    ink = np.uint8(np.ptp(field, axis=2) > 65)
    count, _, components, _ = cv.connectedComponentsWithStats(ink)
    for left, _, width, _, area in components[1:count]:
        if left < trim and left + width < trim + 3 and area > .09*ppm**2:
            return 0
    return trim


def insert_bottom_line(alpha, patch, top, ppm):
    """Replace a shallow ledge only where the raw paper edge stays straight."""
    from scan_maxi_geometry import robust_line

    height, width = alpha.shape
    rows = (alpha[::-1] >= 128).argmax(axis=0)
    flank = max(4, round(.63*ppm))
    delta = rows[2*flank:] - rows[:-2*flank]
    jumps = np.flatnonzero(abs(delta) >= .26*ppm) + flank
    near_fold = jumps[jumps < width*.35]
    if not len(near_fold):
        return None
    gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.gradient(cv.GaussianBlur(gray, (1, 0), 1.), axis=0)
    sample = np.arange(0, width, max(2, round(.20*ppm)))
    hit = grad[:, sample].argmax(axis=0)
    strong = (grad[hit, sample] > 14) & (hit > 2) & (hit+3 < len(gray))
    model = robust_line(sample[strong], hit[strong]+top, ppm)
    if model is None or abs(model[0]) > .035:
        return None
    raw = np.polyval(model, np.arange(width))
    measured = abs(hit+top-raw[sample]) <= .12*ppm
    if np.mean(measured & strong) < .78:
        return None
    step = int(near_fold[len(near_fold)//2])
    local = abs(sample-step) < 3*ppm
    if not local.any() or np.mean((measured & strong)[local]) < .85:
        return None
    wanted = (raw - (height-1-rows))
    normal = np.interp(np.arange(width),sample,(measured & strong).astype(float)) > .7
    if not normal.any():
        return None
    inset = max(.22*ppm, np.quantile(wanted[normal], .95)+.5)
    if inset > .82*ppm:
        return None
    limit = raw - inset
    # Guard the dark printed field. A bright feature inside the paper
    # would make this optional straightening too destructive.
    y = np.arange(len(gray))[:, None]+top
    band = (y >= np.floor(limit)) & (y <= raw-.24*ppm) & normal
    if np.any(band) and np.quantile(gray[band], .985) > 85:
        return None
    return float(model[0]), float(model[1]-inset)


def measure(path, scan, cover, dpi):
    """Use the reference front to locate a candidate, then measure on the source."""
    import scan_discogs as D
    import scan_slots as V

    ppm = dpi/25.4
    with Image.open(path) as output, Image.open(scan) as raw:
        width, height = output.size
        if not (258 <= width/ppm <= 313 and 112 <= height/ppm <= 132):
            return None
        thumbnail = output.convert('RGB')
        thumbnail.thumbnail((1900, 1900), Image.Resampling.BOX)
        small = cv.cvtColor(np.asarray(thumbnail), cv.COLOR_RGB2BGR)
        factor = width/thumbnail.width
        candidate = None
        for points, _, pose in sorted(D.matches(small, [cover]), key=lambda row: row[0], reverse=True):
            if points < 65 or not V.real(pose):
                continue
            corners = cover_corners(pose, cover)*factor
            if (np.max(abs(corners[:2, 1])) > .055*height or
                    np.max(abs(corners[2:, 1]-height)) > .055*height):
                continue
            left, right = corners[:2, 0]
            panel_width = right-left
            if not 115 <= panel_width/ppm <= 150:
                continue
            if -2 <= left/ppm <= 40 and 112 <= (width-right)/ppm <= 150:
                candidate = (float(np.mean(corners[[1, 2], 0])), True)
            elif 112 <= left/ppm <= 150 and -2 <= (width-right)/ppm <= 40:
                candidate = (float(np.mean(corners[[0, 3], 0])), False)
            if candidate:
                break
        if candidate is None:
            return None
        detector = cv.SIFT_create(nfeatures=4500)
        plane = registered_plane(features(output, detector), features(raw, detector))
        if plane is None:
            return None
        center, front_left = candidate
        reach = round(3 * ppm)
        skip = round(3 * ppm)
        start = round(center) - reach
        shift = np.float64([[1, 0, start], [0, 1, skip], [0, 0, 1]])
        patch = source_patch(raw, plane @ shift, 2*reach+1, height-2*skip)
        if patch is None:
            return None
        offset = measured_seam(patch, ppm)
        if offset is None:
            return None
        x = start + offset
        trim = insert_fold_lip(patch, offset, front_left, ppm)
        split = {'column': x, 'front_left': front_left, 'insert_trim_px': trim}
        left, right = (x+trim,width) if front_left else (0,x-trim)
        top = height - round(4*ppm)
        lower = np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]])
        bottom_patch = source_patch(raw, plane @ lower, right-left, height-top+round(.8*ppm))
        if bottom_patch is not None:
            alpha = np.asarray(output.getchannel('A'))[:, left:right]
            line = insert_bottom_line(alpha, bottom_patch, top, ppm)
            if line is not None:
                split['insert_bottom_line'] = line
        return split


def export(path, split):
    """Save both exact crops through temporary files without clobbering outputs."""
    source = Path(path)
    stem = source.stem.removesuffix('_outside')
    paths = [source.with_name(f'{stem}_{part}.png') for part in ('front', 'insert')]
    if any(p.exists() for p in paths):
        return []
    with Image.open(source) as image, TemporaryDirectory(dir=source.parent) as work:
        width, height = image.size
        x = split['column']
        trim = split.get('insert_trim_px', 0)
        boxes = [(0, 0, x, height), (x + trim, 0, width, height)]
        if not split['front_left']:
            boxes = [(x, 0, width, height), (0, 0, x - trim, height)]
        metadata = {k: image.info[k] for k in ('dpi', 'icc_profile') if k in image.info}
        staged = [Path(work)/p.name for p in paths]
        for part, box, target in zip(('front', 'insert'), boxes, staged):
            panel = image.crop(box)
            if part == 'insert' and 'insert_bottom_line' in split:
                alpha = np.array(panel.getchannel('A'))
                line = np.polyval(split['insert_bottom_line'], np.arange(panel.width))
                rows = np.arange(max(0, int(np.min(line))-1), panel.height)
                clip = np.rint(np.clip(line-rows[:, None]+.5, 0, 1)*255).astype(np.uint8)
                np.minimum(alpha[rows[0]:], clip, out=alpha[rows[0]:])
                bottom = np.flatnonzero(alpha.any(axis=1))[-1]+1
                panel.putalpha(Image.fromarray(alpha))
                panel = panel.crop((0, 0, panel.width, bottom))
            panel.save(target, **metadata)
        linked = []
        try:
            for temp, target in zip(staged, paths):
                temp.rename(target)
                linked.append(target)
        except OSError:
            for target in linked:
                target.unlink(missing_ok=True)
            raise
    return [{'path': str(p), 'part': part} for p, part in zip(paths, ('front', 'insert'))]
