"""Last check of straight card cuts against the onset of printed texture."""
from pathlib import Path

import cv2 as cv
import numpy as np

from scan_paper_border import SIDES


def print_band(source, depth, turn, ppm):
    """Sample across the cut, requiring smooth backing and sustained detail."""
    raw, covered, pad = source
    width = len(depth)
    block = round(3 * ppm)
    z = round(1.7 * ppm)
    if width < 24 * block or z > pad or ppm < 12:
        return None
    cols = np.arange(width)
    active = slice(block // 2, -block // 2)
    # Reject notches, steps, and outlines that cannot be described by a line.
    line = np.polyval(np.polyfit(cols[active], depth[active], 1), cols)
    if np.max(abs(line[active] - depth[active])) > 1.1 or np.ptp(line) > ppm:
        return None
    y = pad + np.rint(line).astype(int) + np.arange(-z, z+1)[:, None]
    x = pad + cols
    if not np.rot90(covered, turn)[y, x].all():
        return None
    strip = np.rot90(raw, turn)[y, x]
    centres = np.arange(block, width-block+1, block//2)
    power = np.minimum(abs(np.diff(strip.astype('float32'), axis=1)), 22).mean(2)
    p = np.array([power[:, c-block//2:c+block//2].mean(1) for c in centres])
    p = cv.GaussianBlur(p, (5, 1), .85)
    floor = np.median(p[:, z-round(1.5*ppm):z-round(.8*ppm)], axis=1)
    ref = np.median(p[:, z+round(.17*ppm):z+round(.85*ppm)], axis=1)
    good = (ref > 2.2) & (floor < 1.6) & (ref > 2*floor)
    hits = p > np.maximum(1.9, floor+.35*(ref-floor))[:, None]
    sustained = np.lib.stride_tricks.sliding_window_view(hits, max(3,round(.17*ppm)), axis=1).all(2)
    onset = z-sustained.argmax(1)
    good &= sustained.any(1)
    if good.mean() < .68:
        return None
    return line, centres[good], onset[good], strip, z


def extension(band, ppm):
    line, cols, offsets, strip, z = band
    # Ignore scattered texture and extrapolate at most one quiet end, only
    # where the extension tapers to zero. Never bend the edge around a shadow.
    width = len(line)
    x = cols / (width-1)
    slope, intercept = np.polyfit(x, offsets, 1)
    for _ in range(3):
        fit = slope*x+intercept
        ok = abs(offsets-fit) <= .18*ppm
        if ok.mean() < .70 or np.ptp(x[ok]) < .72:
            return None
        slope, intercept = np.polyfit(x[ok], offsets[ok], 1)
    if abs(slope) > .42*ppm:
        return None
    ends = np.array([intercept, intercept+slope])
    if ends.max() < .31*ppm or ends.max() > .96*ppm:
        return None
    move = np.maximum(0, ends-(.28 if ends.min() > .38*ppm else .19)*ppm)
    for n, portion in enumerate((x < .13, x > .87)):
        if (ok & portion).sum() < 3:
            move[n] = 0
    shift = np.linspace(*move, width)
    if shift.max() < .09*ppm or (offsets >= shift[cols]).mean() < .84:
        return None
    # A shift into the smooth band just outside the print must be refused.
    weak = np.flatnonzero(np.histogram(x[ok], np.linspace(0,1,9))[0] < 2)
    if len(weak) > 1:
        return None
    for j in weak:
        region = slice(j*width//8, (j+1)*width//8)
        if shift[region].max() > .08*ppm:
            # Only bridge a dark, featureless interval if its transition
            # from scanner shadow is independently visible before the cut.
            y = z - np.ceil(shift[region]).astype(int)
            values = strip[:,region].mean(2)
            if np.median(values[z:z+4]) > 50:
                return None
            before = values[y-1,np.arange(len(y))]
            if np.median(before) < .80*np.median(values[z:z+4]):
                return None
    return shift


def restore(path, scans, dpi, audit, excluded):
    from scan_paper_border_review import observations, assessment, extend_outline, save
    losses = [f for f in audit.get('findings', ()) if not f.get('within_tolerance')]
    if (len(scans) != 1 or not losses or not dpi or
            any(f['kind'] != 'missing_paper' for f in losses)):
        return audit
    turn = losses[0]['turn']
    if any(f['turn'] != turn for f in losses) or SIDES[turn] in excluded:
        return audit
    path = Path(path)
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] not in (3,4) or image.dtype != np.uint8:
        return audit
    opaque = image.shape[2] == 3
    if opaque:
        image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    ppm = dpi/25.4
    if not all(112 <= n/ppm <= 132 for n in image.shape[:2]):
        return audit
    if max(np.ptp(f['span_px']) for f in losses) < .55*np.rot90(image,turn).shape[1]:
        return audit
    cv.setRNGSeed(1)
    edges, source = observations(image, scans, ppm, revision=True)
    if source is None:
        return audit
    band = print_band(source, edges[turn].depth, turn, ppm)
    move = extension(band, ppm) if band is not None else None
    if move is None:
        return audit
    result = extend_outline(image, source, band[0]-move, turn, corner_ppm=ppm)
    if result is None:
        return audit
    pixels, _ = result
    cv.setRNGSeed(1)
    after, data = observations(pixels, scans, ppm, revision=True)
    if data is None:
        return audit
    check = assessment(after, ppm, excluded)
    # The upstream audit has already checked the other sides, including
    # repairs and fold evidence. Reuse it only for identical original pixels.
    left, top = result[1]
    h, w = image.shape[:2]
    old = pixels[top:top+h, left:left+w]
    if old.shape != image.shape or not np.array_equal(old[image[:,:,3] == 255], image[image[:,:,3] == 255]):
        return audit
    if any(f['kind'] != 'missing_paper' and not f.get('within_tolerance') for f in check['findings']):
        return audit
    if any(item.get('side') != SIDES[turn] for item in audit.get('unmeasured', ())):
        return audit
    new = print_band(data, after[turn].depth, turn, ppm)
    if not confirmed_band(new, ppm) or np.median(new[2]) < 0 or np.median(new[2]) >= np.median(band[2]):
        return audit
    check['confirmed_sections'] = [item for item in audit.get('confirmed_sections', ())
                                   if item['side'] != SIDES[turn]]
    check['confirmed_sections'].append(proof(SIDES[turn], new))
    for key in ('findings', 'unmeasured'):
        check[key] = [f for f in audit.get(key, ()) if f['side'] != SIDES[turn]]
    check['status'] = ('conflict' if check['findings'] else
                       'unmeasured' if check['unmeasured'] else 'verified')
    save(path, pixels, opaque)
    return dict(check, repaired=[*audit.get('repaired', ()), *losses],
                size_mm=[round(n/ppm, 3) for n in pixels.shape[1::-1]],
                print_band_recovery=dict(side=SIDES[turn], extension_px=[float(move[0]), float(move[-1])]))


def confirmed_band(band, ppm):
    """Distinguish the shadow on coloured backing from the ink boundary."""
    if band is None:
        return False
    line, cols, offsets, strip, z = band
    outer = np.median(strip[:max(2,round(.2*ppm))], axis=0).astype(float)
    if np.mean(np.ptp(outer, axis=1) > 16) < .85:
        return False
    if np.quantile(offsets, .05) < -.32*ppm or np.quantile(offsets,.95) > .44*ppm:
        return False
    # A quiet, dark patch may have no raster at all. Require a shadow
    # trough followed by darker artwork distinct from the coloured backing.
    for block in np.array_split(np.arange(len(line)), 8):
        local = offsets[(cols>=block[0]) & (cols<=block[-1])]
        if len(local) >= 3:
            paper = np.median(strip[z:z+3,block], axis=(0,1))
            backing = np.median(outer[block], axis=0)
            chroma = backing - backing.mean()
            if chroma @ chroma < 80:
                return False
            similarity = float(chroma @ paper / (chroma @ chroma))
            if similarity > .65 and np.linalg.norm(paper-backing) < 140:
                return False
            margin = .36
            if (np.min(paper) > 160 and np.ptp(paper) < 25 and similarity < .12
                    and np.linalg.norm(paper-backing) > 24):
                # Bright neutral paper at a shallow angle against coloured stock.
                margin = .44
            if not -.31*ppm <= np.median(local) <= margin*ppm:
                return False
        else:
            profile = np.median(strip[:,block].mean(2), axis=1)
            inside = np.median(profile[z:z+round(.6*ppm)])
            before = profile[z-round(.85*ppm):z]
            if inside > 50 or profile[:3].mean() < 90:
                return False
            # A glossy rim can be brighter than the black print. Require
            # either a distinct shadow trough or a return to the same black
            # before the cut and across the first half millimetre of print.
            if before.min() >= inside and not (
                    before.max() > inside+15 and
                    np.max(abs(profile[z-1:z+round(.5*ppm)]-inside)) <= 6):
                return False
    return True


def proof(side, band):
    return dict(side=side, basis='card texture beside coloured backing',
                sample_count=len(band[1]), median_px=float(np.median(band[2])))


def check_remaining(path, scans, dpi, audit, excluded, *, can_extend):
    from scan_paper_border_review import observations
    if audit.get('status') not in ('conflict','unmeasured') or audit.get('reason'):
        return audit
    if not dpi or not 12 <= dpi/25.4 <= 78 or len(scans) != 1:
        return audit
    if can_extend:
        audit = restore(path, scans, dpi, audit, excluded)
    issues = [*audit.get('findings',()), *audit.get('unmeasured',())]
    if not issues or any(i.get('kind','missing_paper') != 'missing_paper' for i in issues):
        return audit
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    ppm = dpi/25.4
    if (image is None or image.ndim != 3 or image.dtype != np.uint8 or
            not all(112 <= n/ppm <= 132 for n in image.shape[:2])):
        return audit
    if image.shape[2] == 3:
        image = cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    cv.setRNGSeed(1)
    edges, source = observations(image,scans,ppm,revision=True)
    if source is None:
        return audit
    proofs = []
    for side in dict.fromkeys(i['side'] for i in issues):
        turn = SIDES.index(side)
        if side in excluded:
            continue
        band = print_band(source,edges[turn].depth,turn,ppm)
        if not confirmed_band(band,ppm):
            continue
        proofs.append(proof(side, band))
    if not proofs:
        return audit
    done = {p['side'] for p in proofs}
    findings = [f for f in audit.get('findings',()) if f['side'] not in done]
    missing = [f for f in audit.get('unmeasured',()) if f['side'] not in done]
    return dict(audit, findings=findings, unmeasured=missing,
                confirmed_sections=[*audit.get('confirmed_sections',()),*proofs],
                status='conflict' if findings else 'unmeasured' if missing else 'verified')
