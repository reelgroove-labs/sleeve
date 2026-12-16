"""Fit connected maxi-paper shoulders to registered original scans."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scan_final_check import quarter_turn_matrix
from scan_maxi_final import paper_transition, registered_plane, source_patch
from scan_review_tiles import features


def edge_depth(alpha, maximum):
    """Continuous boundary position from the pixel coverage at the paper edge."""
    row = (alpha >= maximum / 2).argmax(axis=0)
    x = np.arange(alpha.shape[1])
    before = alpha[np.maximum(0, row - 1), x].astype(float) / maximum
    on = alpha[row, x].astype(float) / maximum
    return row + np.where((row > 0) & (before > 0), -before, 1 - on)


def candidate_shoulder(depth, ppm):
    """Locate a substantial shoulder; isolated steps never supply a shoulder."""
    span = min(len(depth) // 2, round(53 * ppm))
    half = max(3, round(.30 * ppm))
    if span <= 6 * half:
        return None
    curve = cv.GaussianBlur(depth[None, :span], (0, 0), max(1., .11 * ppm))[0]
    x = np.arange(3 * half, span - 3 * half)
    descent = curve[x - half] - curve[x + half]
    strong = x[descent >= max(.25 * ppm, .38 * descent.max())]
    if not len(strong):
        return None
    runs = np.split(strong, np.flatnonzero(np.diff(strong) > half) + 1)
    runs = [r for r in runs if r[-1] - r[0] >= max(2, round(.28 * ppm))]
    if not runs:
        return None
    first, last = runs[-1][[0, -1]]
    flank = round(3.2 * ppm)
    left, right = max(1, first-flank), min(len(depth)-2, last+flank)
    if min(first-left, right-last) < 1.7 * ppm or curve[first-half]-curve[last+half] < .72 * ppm:
        return None
    return int(left), int(first), int(last), int(right)


def robust_line(x, y, ppm):
    """Fit one stretch and reject a line that crosses a substantial run of print."""
    if len(x) < 5:
        return None
    keep = np.ones(len(x), bool)
    for _ in range(3):
        model = np.polyfit(x[keep], y[keep], 1)
        error = abs(y-np.polyval(model, x))
        keep = error <= max(1., .075 * ppm, 2.4*np.median(error))
        if keep.sum() < max(5, .76 * len(x)):
            return None
    if np.ptp(x[keep]) < .75 * np.ptp(x):
        return None
    return model


def connected_profile(x, measured, interval, ppm):
    """Fit the two ledges and their diagonal; intersections are shared endpoints."""
    left, first, last, right = interval
    extension = .48 * ppm
    lo = (x <= first-extension)
    hi = (x >= last+extension)
    central = (x >= first) & (x <= last)
    parts = (lo, central, hi)
    if any(p.sum() < 5 for p in parts):
        return None
    lines = [robust_line(x[p], measured[p], ppm) for p in parts]
    if any(line is None for line in lines):
        return None
    a, ramp, b = lines
    if max(abs(a[0]), abs(b[0])) > .13 or not -2.6 <= ramp[0] <= -.22:
        return None
    at = (a[1]-ramp[1])/(ramp[0]-a[0])
    bt = (b[1]-ramp[1])/(ramp[0]-b[0])
    if not (left+.8*ppm < at < bt < right-.8*ppm
            and first-1.6*ppm < at < first+.9*ppm
            and last-.9*ppm < bt < last+1.6*ppm):
        return None
    positions = np.arange(left, right+1)
    line = np.where(positions < at, np.polyval(a, positions),
                    np.where(positions < bt, np.polyval(ramp, positions), np.polyval(b, positions)))
    fitted = np.interp(x, positions, line)
    residual = measured-fitted
    # The complete centre and both endpoints must support the shape.
    for keep in (x < at, (x >= at) & (x <= bt), x > bt):
        if keep.sum() < 5 or np.quantile(abs(residual[keep]), .85) > max(1.6, .13*ppm):
            return None
    return line, residual, (float(at), float(bt))


def fit_weak_shoulder(x, measured, interval, ppm):
    """Fit the junction positions jointly when the rough crop has false ledges."""
    left, first, last, right = interval
    locations = np.arange(left, right+1)
    spacing = max(1, round(.10*ppm))
    delta = round(1.9*ppm)
    best = None
    for a in range(first-delta, first+delta+1, spacing):
        for b in range(last-delta, last+delta+1, spacing):
            in_run = (x > a) & (x < b)
            parts = (x <= a, in_run, x >= b)
            if b-a < .85*ppm or min(p.sum() for p in parts) < 7:
                continue
            def design(u):
                return np.column_stack((np.ones(len(u)), u-left, np.maximum(0,u-a), np.maximum(0,u-b)))
            D = design(x)
            until = np.ones(len(x), bool)
            for _ in range(2):
                fit = np.linalg.lstsq(D[until], measured[until], rcond=None)[0]
                error = abs(D@fit-measured)
                until = error < max(2., .20*ppm)
                if until.sum() < .72*len(x):
                    break
            begin, ramp, end = np.cumsum(fit[1:])
            if max(abs(begin),abs(end)) > .10 or not -2.6 <= ramp <= -.22:
                continue
            if min(until[p].mean() for p in parts) < .75:
                continue
            if np.max(np.diff(np.r_[left,x[until],right])) > .86*ppm:
                continue
            score = np.minimum(error,.27*ppm).mean()
            if best is None or score < best[0]:
                best = (score,design(locations)@fit,measured-D@fit,(a,b))
    return None if best is None else best[1:]


def faint_edge_points(lab, columns, depth, start, outer, ppm):
    """Use a near-paper ridge when pale paper has no strong sustained colour step."""
    half = max(2, round(.18*ppm))
    reach = max(3, round(.30*ppm))
    for col in columns:
        profile = lab[:, col-start]
        exterior = np.median(profile[:reach], axis=0)
        loo = max(reach+half, int(depth[col]-outer-1.5*ppm))
        hii = min(len(profile)-reach-half, int(depth[col]-outer-.02*ppm))
        yy = np.arange(loo, hii)
        if not len(yy):
            continue
        jump = np.linalg.norm(profile[yy+half]-profile[yy-half], axis=1)
        pre = np.linalg.norm(profile[yy-reach]-exterior, axis=1)
        post = np.linalg.norm(profile[yy+reach]-exterior, axis=1)
        quality = jump-.55*pre
        valid = (jump>=3.5) & (post>=pre+2.6) & (pre<=12)
        if valid.any():
            z = np.where(valid, quality, -np.inf).argmax()
            yield col, yy[z]+outer

def observe_shoulder(source, plane, transform, depth, interval, ppm):
    left, _, _, right = interval
    outer = int(np.floor(depth[left:right+1].min() - 2.2*ppm))
    inner = int(np.ceil(depth[left:right+1].max() + 1.85*ppm))
    support = max(1, round(.075*ppm))
    start = left-support
    translation = np.float64([[1, 0, start], [0, 1, outer], [0, 0, 1]])
    raw = source_patch(source, plane @ transform @ translation,
                       right-start+support+1, inner-outer)
    if raw is None:
        return None
    columns = np.arange(left, right+1, max(1, round(.085*ppm)))
    blur = cv.GaussianBlur(cv.cvtColor(raw, cv.COLOR_RGB2LAB).astype('float32'),
                          (0,0), max(.8, .075*ppm), sigmaY=max(.8, .075*ppm))
    profiles = [np.median(raw[:, col-start-support:col-start+support+1], axis=1)
                for col in columns]
    weak = [blur[:,col-start] for col in columns]
    for collection, threshold in ((profiles, 10.), (weak, 7.), (weak, 4.5)):
        points = []
        for col, profile in zip(columns, collection):
            levels = paper_transition(profile, ppm, minimum_contrast=threshold)
            if levels is not None:
                measured = np.mean(levels)+outer
                if -.2*ppm <= depth[col]-measured <= 1.65*ppm:
                    points.append((col, measured))
        if len(points) < .68*len(columns):
            continue
        x, observed = np.asarray(points).T
        if np.max(np.diff(np.r_[left, x, right])) > .86*ppm:
            continue
        fit = connected_profile(x, observed, interval, ppm)
        if fit is not None:
            return fit, raw[:, support:-support], outer
    points = list(faint_edge_points(blur, columns, depth, start, outer, ppm))
    if len(points) >= .78*len(columns):
        x, observed = np.asarray(points).T
        if np.max(np.diff(np.r_[left, x, right])) <= .66*ppm:
            fit = connected_profile(x, observed, interval, ppm)
            if fit is None:
                fit = fit_weak_shoulder(x, observed, interval, ppm)
            if fit is not None:
                return fit, raw[:, support:-support], outer
    return None


def verified_hidden_print(image, raw, row0, columns, old, cut, ppm, maximum, *, radius_mm=.09):
    """Require the hidden RGB pixels to agree with the matched original paper."""
    out = image[row0 if row0 >= 0 else 0:row0+len(raw), columns, :3]
    requested = np.arange(max(0,row0),row0+len(raw))[:, None]
    new = (requested+1 > cut) & (requested < old) & (cut < old-.15)
    if not new.any():
        return True
    paper = raw[max(0,-row0):, :, ::-1]
    if out.shape != paper.shape:
        return False
    proxy = (out.astype('float32') * (255/maximum))
    radius = max(.9, radius_mm*ppm)
    rgb = cv.GaussianBlur(proxy, (0,0), radius)
    source = cv.GaussianBlur(paper.astype('float32'), (0,0), radius)
    reference = (requested >= old+.34*ppm) & (requested < old+.95*ppm)
    delta = rgb-source
    if not reference.any():
        return False
    offset = np.median(delta[reference], axis=0)
    error = np.linalg.norm(delta-offset, axis=2)
    tolerance = min(32., max(14., 2.2*np.quantile(error[reference], .85)))
    return np.quantile(error[new], .9) <= tolerance


def observed_fold(source, plane, height, ppm):
    """Confirm a crease ridge and the following panel boundary over the whole insert."""
    skip = round(3 * ppm)
    transform = np.float64([[1, 0, 0], [0, 1, skip], [0, 0, 1]])
    raw = source_patch(source, plane @ transform, round(4.5*ppm), height-2*skip)
    if raw is None:
        return None
    lab = cv.GaussianBlur(cv.cvtColor(raw, cv.COLOR_RGB2LAB).astype('float32'),
                          (0,0), max(.85, .068*ppm))
    radius = max(1, round(.085*ppm))
    gradient = np.linalg.norm(lab[:,2*radius:]-lab[:,:-2*radius], axis=2)
    bands = np.array_split(np.arange(len(lab)), 18)
    strength = np.stack([np.mean(gradient[rows], axis=0) for rows in bands])
    y = np.array([rows.mean()+skip for rows in bands])
    lo, hi = round(1.13*ppm), round(3.0*ppm)
    denom = strength[:,lo-radius:hi-radius].max(axis=1)
    if np.min(denom) < 6:
        return None
    relative = strength/denom[:,None]
    intercepts = np.arange(lo, hi)
    offsets = np.linspace(-.85*ppm, .85*ppm, 65)
    sampled = np.rint(intercepts[None,:,None]+offsets[:,None,None]*(y/height-.5)).astype(int)
    valid = (sampled >= radius) & (sampled < strength.shape[1]+radius)
    if not valid.all():
        return None
    support = relative[np.arange(len(y)), sampled-radius]
    strongest = np.unravel_index(support.mean(axis=2).argmax(), support.shape[:2])
    if (support[strongest].mean() < .84 or np.mean(support[strongest] >= .73) < .83
            or np.min([third.mean() for third in np.array_split(support[strongest], 3)]) < .78):
        return None
    # A printed rule can be long and straight. A genuine crease has a
    # parallel light ridge on its other lip and a dark trough between them.
    centers = sampled[strongest]
    luminance = np.stack([np.mean(lab[rows,:,0],axis=0) for rows in bands])
    readings = []
    for center, profile in zip(centers, luminance):
        a,b = center-round(.54*ppm), center-round(.23*ppm)
        peak = a+int(np.argmax(profile[a:b+1]))
        trough = peak+int(np.argmin(profile[peak:center]))
        panel = np.median(profile[center+radius:center+4*radius+1])
        readings.append(profile[peak]-profile[trough] >= 7 and panel-profile[trough] >= 13)
    if np.mean(readings) < .78 or min(t.mean() for t in np.array_split(np.array(readings),3)) < .66:
        return None
    x = intercepts[strongest[1]]+offsets[strongest[0]]*(np.arange(height)/height-.5)
    # Carry the independently located lip through the full short side.
    return np.ceil(x+.09*ppm).astype(int)


def extend_past_shelf(depth, interval, ppm):
    """Include a ledge-to-ledge jump just beyond the short shoulder probe."""
    left, first, last, right = interval
    distance = round(6.7*ppm) - round(3.2*ppm)
    support = max(5, round(.43*ppm))
    lo, hi = max(1,left-distance), min(len(depth)-2,right+distance)
    for start, stop in ((lo,left+support), (right-support,hi)):
        start=max(start,support)
        stop=min(stop,len(depth)-support)
        positions = np.flatnonzero(abs(np.diff(depth[start-1:stop])) >= .88)+start
        for position in positions:
            step = abs(depth[position]-depth[position-1])
            before=depth[position-support:position]
            after=depth[position:position+support]
            if step <= max(2.,.13*ppm) and max(np.ptp(before),np.ptp(after)) < .29:
                return lo, first, last, hi
    return interval


def joined_cut(columns, old, raw, joins, before, after, ppm):
    """Continue the established straight frame through the raw-derived diagonal."""
    at,bt = joins
    ramp = (columns >= at+.12*ppm) & (columns <= bt-.12*ppm)
    if ramp.sum() < 5:
        return None
    left = robust_line(columns[before], old[before], ppm)
    right = robust_line(columns[after], old[after], ppm)
    if left is None or right is None or max(abs(left[0]),abs(right[0])) > .13:
        return None
    if np.quantile(abs(old[before]-np.polyval(left,columns[before])),.85) > .12*ppm:
        return None
    if np.quantile(abs(old[after]-np.polyval(right,columns[after])),.85) > .12*ppm:
        return None
    margin = old-raw
    diagonal = np.polyfit(columns[ramp], raw[ramp], 1)
    diagonal[1] += .5*(np.median(margin[before])+np.median(margin[after]))
    cuts = [(edge[1]-diagonal[1])/(diagonal[0]-edge[0]) for edge in (left,right)]
    start,stop = cuts
    if not (columns[0]+.85*ppm < start < stop < columns[-1]-.85*ppm
            and max(abs(start-at),abs(stop-bt)) <= 1.15*ppm):
        return None
    return np.where(columns<start,np.polyval(left,columns),
                    np.where(columns>stop,np.polyval(right,columns),np.polyval(diagonal,columns)))


def write_shoulder_alpha(alpha, columns, old, cut, maximum):
    """Replace the old antialias fringe as well as the moved contour."""
    # The half-coverage location does not include the inner antialias
    # pixels of a previously warped mask. If they survive an outward
    # correction, they leave a second, translucent line inside the paper.
    limit = np.ceil(np.maximum(old, cut)).astype(int) + 2
    height = min(len(alpha), int(limit.max())+1)
    rows = np.arange(height)[:, None]
    coverage = np.clip(rows+1-cut, 0, 1)
    target = np.rint(maximum*coverage).astype(alpha.dtype)
    # The approved boundary makes every row on its exterior transparent.
    affected = (rows <= limit) & (abs(old-cut) > .05)
    alpha[:height, columns] = np.where(affected, target, alpha[:height, columns])


def connected_end_segments(depth, interval, ppm):
    """Propose straight ledges and diagonals with common endpoints."""
    stop = interval[-1]
    columns = np.arange(stop+1)
    curve = np.float32(np.column_stack((columns, depth[columns])))
    # Leave the measured size and position of cutouts in place. Small
    # deviations on the ledges do not call for a new corner.
    outline = cv.approxPolyDP(curve, .33*ppm, False).reshape(-1, 2)
    if len(outline) < 3 or len(outline) > 6:
        return []
    return [(int(a[0]), int(b[0]), float(a[1]), float(b[1]))
            for a, b in zip(outline[:-1], outline[1:])]


def supported_segment(columns, target, readings, ppm):
    """Verify a straight segment against original edge transitions at spaced stations."""
    x0, x1 = columns[[0, -1]]
    measured = readings[(readings[:, 0] >= x0) & (readings[:, 0] <= x1)]
    if len(measured) < 6:
        return False
    x, y = measured.T
    gap = np.interp(x, columns, target)-y
    # Agreement on each third prevents one sharp patch, printed letter
    # or scratch from establishing an entire ledge.
    groups = np.minimum(2, np.floor(3*(x-x0)/max(1,x1-x0)).astype(int))
    agreeing = (.05*ppm <= gap) & (gap <= 1.30*ppm)
    for group in range(3):
        part = groups == group
        if np.count_nonzero(agreeing & part) < 2:
            return False
        if np.mean(agreeing[part]) < .66:
            return False
    if np.ptp(np.percentile(gap[agreeing], [10, 90])) > .85*ppm:
        return False
    return True


def coherent_faint_diagonal(lab, start, outer, columns, cut, readings, ppm):
    """Corroborate a faint diagonal from both ends and a coherent middle gradient."""
    if abs(cut[-1]-cut[0]) < .22*len(cut):
        return False
    x0, x1 = columns[[0, -1]]
    margin = max(2, round(.10*ppm))
    xs = columns[margin:-margin]
    if len(xs) < 15 or xs[0] < start:
        return False
    keep = (readings[:, 0] >= x0) & (readings[:, 0] <= x1)
    x, y = readings[keep].T
    inset = np.interp(x, columns, cut)-y
    end = (x <= x0+.35*(x1-x0)) | (x >= x1-.35*(x1-x0))
    if (np.count_nonzero(x[end] < (x0+x1)/2) < 2 or np.count_nonzero(x[end] >= (x0+x1)/2) < 2
            or np.ptp(np.percentile(inset[end], [10, 90])) > .32*ppm):
        return False
    target = np.interp(xs, columns, cut)-np.median(inset[end])-outer
    if not .13*ppm < np.median(inset[end]) < 1.20*ppm:
        return False
    reach = max(2, round(.17*ppm))
    for adjust in range(-margin, margin+1):
        iy = np.rint(target+adjust).astype(int)
        if iy.min() < reach or iy.max()+reach >= len(lab):
            continue
        movement = lab[iy+reach, xs-start]-lab[iy-reach, xs-start]
        means = np.array([group.mean(axis=0) for group in np.array_split(movement, 3)])
        combined = np.mean(means, axis=0)
        if np.linalg.norm(combined) >= 2.45 and np.min(means @ combined)/np.linalg.norm(combined) >= 2.10:
            return True
    return False


def straighten_confirmed_ends(image, source, dpi):
    """Straighten only small irregularities on an already measured maxi contour."""
    ppm = dpi/25.4
    maximum = np.iinfo(image.dtype).max
    output = image if maximum == 255 else cv.convertScaleAbs(image, alpha=255/maximum)
    detector = cv.SIFT_create(nfeatures=4500)
    final = Image.fromarray(cv.cvtColor(output, cv.COLOR_BGRA2RGBA))
    plane = registered_plane(features(final, detector), features(source, detector))
    if plane is None:
        return image, []
    made = image
    notes = []
    for turn in (0, 2):
        oriented = np.rot90(image, turn)
        geometry = quarter_turn_matrix(oriented.shape, 90*turn)
        for mirrored in (False, True):
            view = oriented[:, ::-1] if mirrored else oriented
            depth = edge_depth(view[:round(8*ppm), :, 3], maximum)
            interval = candidate_shoulder(depth, ppm)
            if interval is None:
                continue
            segments = connected_end_segments(depth, interval, ppm)
            if not segments:
                continue
            transform = geometry @ np.float64([[-1,0,len(depth)-1],[0,1,0],[0,0,1]]) if mirrored else geometry
            stop = segments[-1][1]
            start = max(3, round(.10*ppm))
            outer = -round(2.2*ppm)
            inner = round(max(depth[:stop+1])+1.85*ppm)
            matrix = plane @ transform @ np.float64([[1,0,start],[0,1,outer],[0,0,1]])
            raw = source_patch(source, matrix, stop-start+1, inner-outer)
            if raw is None:
                continue
            lab = cv.GaussianBlur(cv.cvtColor(raw, cv.COLOR_RGB2LAB).astype('float32'),
                                  (0,0), max(.8, .075*ppm), sigmaY=max(.8, .075*ppm))
            stations = np.arange(start+2, stop, max(2, round(.17*ppm)))
            readings = np.asarray(list(faint_edge_points(lab, stations, depth, start, outer, ppm)))
            if readings.ndim != 2:
                continue
            replacements = []
            for left, right, y0, y1 in segments:
                columns = np.arange(left, right+1)
                cut = np.linspace(y0, y1, len(columns))
                old = depth[columns]
                nudge = cut-old
                if max(abs(nudge)) < 1.15 or max(abs(nudge)) > .36*ppm:
                    continue
                if not (supported_segment(columns, cut, readings, ppm)
                        or coherent_faint_diagonal(lab, start, outer, columns, cut, readings, ppm)):
                    continue
                first = max(left, start)
                observed = raw[:, first-start:right-start+1]
                # Comparing a slightly broader neighbourhood suppresses
                # halftone dots for a tiny change on an already matched edge.
                radius = .19 if nudge.min() >= -.14*ppm else .09
                if nudge.min() < -.15 and not verified_hidden_print(
                        view, observed, outer, columns[first-left:], old[first-left:], cut[first-left:],
                        ppm, maximum, radius_mm=radius):
                    continue
                replacements.append((columns, old, cut, float(max(abs(nudge)))))
            substantial = [columns for columns, _, _, change in replacements if change >= .09*ppm]
            for columns, old, cut, change in replacements:
                left, right = columns[[0, -1]]
                # Leave isolated sub-tolerance differences alone. A small
                # adjoining correction can still finish a measured join.
                if not any(left <= segment[-1] and right >= segment[0] for segment in substantial):
                    continue
                if made is image:
                    made = image.copy()
                alpha = np.rot90(made[:, :, 3], turn)
                if mirrored:
                    alpha = alpha[:, ::-1]
                write_shoulder_alpha(alpha, columns, old, cut, maximum)
                notes.append(dict(side='top' if turn == 0 else 'bottom', kind='straight_source_segment',
                                  end=('right' if mirrored else 'left') if turn == 0 else ('left' if mirrored else 'right'),
                                  span_px=[int(left),int(right)], max_change_px=round(change, 2)))
    return made, notes


def measure_panel_folds(source, plane, shape, ppm, expected):
    """Measure the two short sides in source coordinates, independently of the alpha mask."""
    from scan_cd_maxi_edge import confirm_inset_panel_fold, panel_fold

    reach = round(4.5 * ppm)
    margin = round(3 * ppm)
    for turn, side in ((1, 'right'), (3, 'left')):
        height, width = shape[::-1]
        orientation = quarter_turn_matrix((height, width), 90*turn)
        shift = np.float64([[1, 0, margin], [0, 1, -reach], [0, 0, 1]])
        patch = source_patch(source, plane @ orientation @ shift, width-2*margin, 2*reach+1)
        if patch is None:
            continue
        band = patch.transpose(1, 0, 2)
        endpoints = panel_fold(band, reach, ppm)
        if endpoints is None and side == expected:
            endpoints = confirm_inset_panel_fold(band, reach, ppm)
        if endpoints is None:
            continue
        slope = (endpoints[1]-endpoints[0]) / (width-2*margin-1)
        yield side, endpoints + np.array([-margin, margin])*slope


def confirm_worn_right_edge(source, plane, shape, ppm, trim):
    from scan_cd_maxi_edge import confirms_worn_fold_trim

    height, width = shape
    reach = round(4.5 * ppm)
    margin = round(3 * ppm)
    orientation = quarter_turn_matrix((width, height), 90)
    shift = np.float64([[1, 0, margin], [0, 1, -reach], [0, 0, 1]])
    patch = source_patch(source, plane @ orientation @ shift, height-2*margin, 2*reach+1)
    if patch is None:
        return False
    band = cv.cvtColor(patch.transpose(1, 0, 2)[:, ::-1], cv.COLOR_RGB2BGR)
    return confirms_worn_fold_trim(band, reach, ppm, trim)


def correct_panel_folds(image, witnesses, ppm, expected):
    """Trim adjoining paper only when every measured crease agrees."""
    notes = []
    cuts = {}
    for side in ('left', 'right'):
        readings = [(name, ends) for name, found, ends in witnesses if found == side]
        if not readings:
            if side == expected:
                notes.append(dict(side=side, kind='panel_fold', status='unmeasured'))
            continue
        offsets = np.stack([ends for _, ends in readings])
        note = dict(side=side, kind='panel_fold', sources=[name for name, _ in readings])
        notes.append(note)
        if np.max(np.ptp(offsets, axis=0)) > .2*ppm:
            note['status'] = 'conflict'
            continue
        ends = np.median(offsets, axis=0)
        note['offset_mm'] = np.round(ends / ppm, 3).tolist()
        note['status'] = 'measured'
        if np.min(ends) >= .20*ppm:
            # Positive offsets put the crease inside the export. Pixels in
            # that strip belong to the adjoining panel. Negative offsets
            # require recovery from the raw scan and never trigger a trim.
            cuts[side] = ends
            note['status'] = 'trimmed'
    if not cuts:
        return image, notes
    made = image.copy()
    maximum = np.iinfo(made.dtype).max
    margins = {}
    for side, ends in cuts.items():
        # The right-hand strip was measured bottomward and the left upward.
        depth = np.linspace(*(ends if side == 'right' else ends[::-1]), made.shape[0])
        trim = int(np.ceil(depth.max())) + 1
        alpha = made[:, :trim, 3] if side == 'left' else made[:, -trim:, 3][:, ::-1]
        coverage = np.clip(np.arange(trim)[None, :] - depth[:, None] + 1, 0, 1)
        np.minimum(alpha, np.rint(maximum*coverage).astype(made.dtype), out=alpha)
        margins[side] = int(np.floor(depth.min()))
    right = made.shape[1] - margins.get('right', 0)
    return made[:, margins.get('left', 0):right], notes


def fit_edge_geometry(image, scans, dpi, *, check_fold=False, panel_part=False, expected_fold=None, worn_fold_trim=0):
    """Use raw scans to replace only confirmed shoulder spans before PNG encoding."""
    if len(image.shape) != 3 or image.shape[2] != 4 or not dpi:
        return image, []
    ppm = dpi/25.4
    if not 6 <= ppm <= 75:
        return image, []
    maximum = np.iinfo(image.dtype).max
    output = image if image.dtype == np.uint8 else cv.convertScaleAbs(image, alpha=1/257)
    preview = Image.fromarray(cv.cvtColor(output, cv.COLOR_BGRA2RGBA))
    detector = cv.SIFT_create(nfeatures=4500)
    final_features = features(preview, detector)
    made = image
    notes = []
    candidates = []
    # The notch belongs to an edge. Rotation and reversal are coordinate
    # changes only, independent of title, slot, and original scan direction.
    for turn in (0, 2):
        alpha = np.rot90(image[:, :, 3], turn)
        depths = edge_depth(alpha[:round(8*ppm)], maximum)
        matrix = quarter_turn_matrix(alpha.shape, 90*turn)
        for mirrored in (False, True):
            depth = depths[::-1] if mirrored else depths
            coord = matrix @ np.float64([[-1,0,len(depth)-1],[0,1,0],[0,0,1]]) if mirrored else matrix
            interval = candidate_shoulder(depth, ppm)
            if interval is not None:
                wider = extend_past_shelf(depth, interval, ppm)
                candidates.append((turn, mirrored, depth, coord, wider, wider != interval))
    measurements = [[] for _ in candidates]
    folds = []
    panel_folds = []
    worn_checks = []
    for path in dict.fromkeys(scans):
        if not candidates and not check_fold and not panel_part:
            break
        try:
            with Image.open(path) as source:
                plane = registered_plane(final_features, features(source, detector))
                if plane is None:
                    continue
                if panel_part:
                    panel_folds.extend((Path(path).name, side, ends)
                                       for side, ends in measure_panel_folds(source, plane, image.shape[:2], ppm, expected_fold))
                if panel_part and expected_fold == 'right' and worn_fold_trim:
                    worn_checks.append((Path(path).name, confirm_worn_right_edge(source, plane, image.shape[:2], ppm, worn_fold_trim)))
                if check_fold:
                    fold = observed_fold(source, plane, image.shape[0], ppm)
                    if fold is not None:
                        folds.append((Path(path).name, fold))
                for target, (_, _, depth, coord, interval, _) in zip(measurements, candidates):
                    fit = observe_shoulder(source, plane, coord, depth, interval, ppm)
                    if fit is not None:
                        target.append((Path(path).name, fit))
        except (OSError, ValueError, cv.error):
            continue
    for (turn, mirrored, depth, _, interval, extended), witnesses in zip(candidates, measurements):
        if not witnesses:
            continue
        profiles = np.stack([proof[0][0] for _, proof in witnesses])
        if np.max(np.ptp(profiles, axis=0)) > .23*ppm:
            continue
        raw_line = np.median(profiles, axis=0)
        left, first, last, right = interval
        columns = np.arange(left, right+1)
        old = depth[columns]
        before = columns < first-.45*ppm
        after = columns > last+.45*ppm
        margin = old-raw_line
        near, far = np.median(margin[before]), np.median(margin[after])
        if min(near, far) < .06*ppm or max(near, far) > 1.35*ppm:
            continue
        at, bt = np.median([proof[0][2] for _, proof in witnesses], axis=0)
        # Carry the measured frame's inset through the diagonal as a
        # continuous offset. Neither end is allowed a separate pixel step.
        inset = np.interp(columns, [at, bt], np.maximum([near, far], .19*ppm))
        proposed = joined_cut(columns, old, raw_line, (at,bt), before, after, ppm) if extended else None
        if proposed is None:
            proposed = raw_line + inset
        taper = max(2, round(1.15*ppm))
        blend = np.minimum(np.clip((columns-left)/taper, 0, 1), np.clip((right-columns)/taper, 0, 1))
        changes = blend*(proposed-old)
        # A larger outward move is allowed only with matching retained
        # source colour, checked below. Keep the inward limit separate.
        if np.max(changes) > .82*ppm or np.min(changes) < -.95*ppm or np.max(abs(changes)) < .80:
            continue
        cut = old + changes
        oriented = np.rot90(image, turn)
        if mirrored:
            oriented = oriented[:, ::-1]
        if np.min(changes) < -.15 and not all(
                verified_hidden_print(oriented, raw, row0, columns, old, cut, ppm, maximum)
                for _, (_, raw, row0) in witnesses):
            continue
        if made is image:
            made = image.copy()
        alpha = np.rot90(made[:, :, 3], turn)
        if mirrored:
            alpha = alpha[:, ::-1]
        write_shoulder_alpha(alpha, columns, old, cut, maximum)
        notes.append(dict(side='top' if turn == 0 else 'bottom',
                          end=('right' if mirrored else 'left') if turn == 0 else ('left' if mirrored else 'right'),
                          points=[np.round(proof[0][2], 2).tolist() for _, proof in witnesses],
                          sources=[name for name, _ in witnesses],
                          max_inset_px=round(float(np.max(changes)),2),
                          max_recovered_px=round(float(-np.min(changes)),2)))
    if folds and not any(side == 'left' for _, side, _ in panel_folds) and np.max(np.ptp([fold for _, fold in folds],axis=0)) < .25*ppm:
        fold = np.rint(np.median([line for _, line in folds],axis=0)).astype(int)
        trim = int(fold.min())
        if made is image:
            made = image.copy()
        # One straight fold, then discard the now-empty columns. The
        # remaining sliver at the ends expresses the actual slope.
        columns = np.arange(int(fold.max()))
        alpha = made[:,:len(columns),3]
        alpha[columns[None,:] < fold[:,None]] = 0
        made = made[:,trim:]
        notes.append(dict(side='left', kind='fold', sources=[name for name, _ in folds],
                          trim_px=[int(fold[0]), int(fold[-1])]))
    if candidates and len(scans) == 1:
        try:
            with Image.open(scans[0]) as source:
                made, end_notes = straighten_confirmed_ends(made, source, dpi)
        except (OSError, ValueError, cv.error):
            return made, notes
        notes.extend(end_notes)
    if panel_part:
        made, panel_notes = correct_panel_folds(made, panel_folds, ppm, expected_fold)
        if worn_checks and len(worn_checks) == len(set(scans)) and all(ok for _, ok in worn_checks):
            for note in panel_notes:
                if note['side'] == 'right' and note['status'] == 'unmeasured':
                    note.update(status='worn_trim_confirmed', trim_px=worn_fold_trim,
                                sources=[name for name, _ in worn_checks])
        notes.extend(panel_notes)
    return made, notes
