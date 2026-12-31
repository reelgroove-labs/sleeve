"""Preserve screened linework cut in two by a maxi panel's safety margin."""
import cv2 as cv
import numpy as np

from scan_paper_border import SIDES


def preserve_print(raw, covered, turn, line, pad, ppm):
    """Look for a continuous printed stroke joining two ends inside the cut.

    Work in registered source pixels, from the backing towards the artwork.
    The two flanks supply independent paper limits where the stroke itself
    hides the transition. A flat bright band or a cast shadow cannot qualify.
    """
    if ppm < 15:
        return line, []
    px = lambda mm: max(1, round(mm * ppm))
    width = len(line)
    x = np.arange(width)
    depth = np.arange(-px(.85), px(.40)+1)
    y = pad + np.rint(line).astype(int) + depth[:, None]
    area = np.rot90(covered, turn)
    valid = (y >= 0) & (y < area.shape[0])
    y = np.clip(y, 0, area.shape[0]-1)
    present = (valid & area[y, pad+x]).all(axis=0)
    strip = np.rot90(raw, turn)[y, pad+x]
    gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype(np.float32)
    kernel = (2*px(.13)+1, 1)
    light = cv.blur(gray, kernel)
    grain = cv.blur(abs(gray-light), kernel)
    printed = (grain > 14) & (light > 96)
    outside = (depth >= -px(.21)) & (depth <= -px(.12))
    inside = (depth >= 0) & (depth <= px(.14))
    bridge = printed[outside].mean(axis=0) >= .60
    arms = printed[inside].mean(axis=0) >= .50
    # Close only gaps on the scale of a few halftone dots.
    joined = cv.morphologyEx(bridge[None].astype(np.uint8), cv.MORPH_CLOSE,
                             np.ones((1, 2*px(.12)+1), np.uint8))[0]
    bounds = np.flatnonzero(np.diff(joined, prepend=0, append=0)).reshape(-1, 2)
    shift = np.zeros(width, dtype=np.float32)
    notes = []
    for left, right in bounds:
        span = right-left
        if not 1.8*ppm <= span <= 12*ppm:
            continue
        shoulder = px(.95)
        taper = px(6.)
        a, b = left-shoulder-taper, right+shoulder+taper
        if a < 0 or b > width or not present[a:b].all() or np.ptp(line[a:b]) > 1.1:
            continue
        centre = slice(left+span//3, right-span//3)
        if (min(arms[left-shoulder:left+span//4].sum(),
                arms[right-span//4:right+shoulder].sum()) < .42*ppm
                or np.median(light[inside, centre]) > 73
                or bridge[centre].mean() < .76):
            continue
        # The excluded strip must be print, distinct from the quiet backing.
        far = depth < -.64*ppm
        if (np.quantile(grain[far, a:b], .90) > 7
                or np.median(light[far, a:b]) < 160):
            continue
        # Locate a sharp, stable backing-to-stock transition independently
        # on each side. Stay at least two native pixels inside that transition.
        band = (depth[1:-1] >= -.55*ppm) & (depth[1:-1] <= -.12*ppm)
        fall = (light[:-2]-light[2:])[band]
        pos = depth[1:-1][band][fall.argmax(axis=0)]
        dark = (fall.max(axis=0) > 58) & (np.median(light[inside], axis=0) < 80)
        limits = []
        for flank in (slice(a, left-shoulder), slice(right+shoulder, b)):
            witness = dark[flank]
            if witness.mean() < .78:
                break
            samples = pos[flank][witness]
            lo, hi = np.quantile(samples, [.08, .92])
            if hi-lo > max(1.5, .08*ppm):
                break
            limits.append(hi)
        if len(limits) != 2 or abs(limits[0]-limits[1]) > .09*ppm:
            continue
        # A quantile can fall between pixel rows. Round the available space
        # down so the safety margin is never reduced by a fractional pixel.
        amount = min(px(.21), int(np.floor(-max(limits)))-max(2, px(.08)))
        if amount < px(.17):
            continue
        # Carry one straight inset as far as the physical transition proves
        # it safe. Ease back to the existing cut at corners and shoulders.
        # This keeps the silhouette independent of the width of the motif.
        row = np.flatnonzero(depth == -amount)[0]
        safe = ((pos <= -amount-2) & (fall.max(axis=0) > 58) & (light[row] < 110))
        safe |= (grain[row] > 13) & (light[row] > 60)
        safe[left-shoulder:right+shoulder] = True
        safe = cv.morphologyEx(safe[None].astype(np.uint8), cv.MORPH_CLOSE,
                               np.ones((1, 2*px(.24)+1), np.uint8))[0].astype(bool)
        safe &= present & (abs(line-line[left]) < 1.1) & (np.median(light[far], axis=0) > 160)
        limit = np.flatnonzero(~safe)
        a = max(px(.65), 1+limit[limit < left].max(initial=-1))
        b = min(width-px(.65), limit[limit >= right].min(initial=width))
        if a > left-shoulder-taper or b < right+shoulder+taper or not safe[a:b].all():
            continue
        blend = np.minimum(1., np.minimum(x[a:b]-a, b-1-x[a:b])/taper)
        move = amount*blend**2*(3.-2.*blend)
        shift[a:b] = np.maximum(shift[a:b], move)
        notes.append(dict(side=SIDES[turn], turn=turn, kind='preserved_printed_stroke',
                          span_px=[int(left), int(right-1)], depth_mm=round(float(amount/ppm), 3)))
    return line-shift if notes else line, notes


def reveal_strokes(image, raw, covered, pad, edges, depths):
    """Extend an otherwise verified edge without recutting its neighbours."""
    h, w = image.shape[:2]
    if (pad < 2 or not h or not w or image.shape != (h, w, 4)
            or raw.shape != (h+2*pad, w+2*pad, 3) or raw.shape[:2] != covered.shape):
        return None
    stage = cv.copyMakeBorder(image, pad, pad, 0, 0, cv.BORDER_CONSTANT)
    for turn in (0, 2):
        before = np.asarray(edges[turn].depth, dtype=np.intp)
        after = np.asarray(depths[turn], dtype=float)
        if (before.shape != (w,) or after.shape != (w,) or not np.isfinite(after).all()
                or before.min() < 0 or before.max() >= h):
            return None
        cols = np.flatnonzero(after < before)
        if not len(cols):
            continue
        view = np.rot90(stage, turn)
        # Work only in the narrow band just outside the original ink. A
        # rounded mask depth cannot replace the original partial coverage.
        amount = before[cols]-after[cols]
        if amount.max() > pad-1:
            return None
        rows = pad + before[cols] + np.arange(-int(np.ceil(amount.max()))-1, 1, dtype=np.intp)[:, None]
        alpha = view[rows, cols, 3]
        edge = before[cols]+.5-(alpha[-1].astype(float)+alpha[-2])/255
        target = np.rint(255*np.clip(rows-pad-edge+amount+.5, 0, 1)).astype(np.uint8)
        iy, ix = np.nonzero(target > alpha)
        y, x = rows[iy, ix], cols[ix]
        if not np.rot90(covered, turn)[y, pad+x].all():
            return None
        new = alpha[iy, ix] == 0
        view[y[new], x[new], :3] = np.rot90(raw, turn)[y[new], pad+x[new]]
        view[y, x, 3] = target[iy, ix]
    visible = np.flatnonzero(stage[:, :, 3].any(axis=1))
    if not len(visible):
        return None
    return stage[min(pad, visible[0]):max(len(stage)-pad, visible[-1]+1)]
