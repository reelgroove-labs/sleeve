"""Fit the native paper edges of a separately scanned maxi-single panel."""
from functools import partial

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

SIDES = ("top", "right", "bottom", "left")


def preview(pixels):
    if pixels.dtype == np.uint16:
        return cv.convertScaleAbs(pixels, alpha=1 / 257)
    return pixels


def registration(source, reference):
    sift = cv.SIFT_create(nfeatures=9500, contrastThreshold=.024)

    def features(image):
        gray = cv.cvtColor(preview(image[:, :, :3]), cv.COLOR_BGR2GRAY)
        scale = min(.56, 2050 / max(gray.shape))
        reduced = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        keys, descriptors = sift.detectAndCompute(reduced, None)
        positions = np.float32([key.pt for key in keys]) / scale
        return positions, descriptors

    src, source_features = features(source)
    dst, reference_features = features(reference)
    pairs = cv.BFMatcher().knnMatch(source_features, reference_features, k=2)
    good = [a for a, b in pairs if a.distance < .72 * b.distance]
    points = np.float32([src[m.queryIdx] for m in good])
    targets = np.float32([dst[m.trainIdx] for m in good])
    matrix, mask = cv.findHomography(points, targets, cv.RANSAC, 3.2)
    if matrix is None or mask.sum() < 100:
        raise ValueError("The reference artwork could not be registered to the source.")
    inliers = mask.ravel().astype(bool)
    projected = cv.perspectiveTransform(points[inliers, None], matrix)[:, 0]
    error = np.linalg.norm(projected - targets[inliers], axis=1)
    if np.quantile(error, .90) > 2.4:
        raise ValueError("The source registration was too imprecise at native resolution.")
    return matrix, int(inliers.sum()), float(np.median(error))


def measure_edge(aligned, reference_alpha, turn, pad, ppm, *, predicted=None, chromatic=False,
                 source_coverage=None, first_contact=False):
    """Sample paper-to-backing contrast along one side in its rectified plane."""
    edge = np.rot90(reference_alpha, turn)
    raw = np.rot90(aligned, turn)
    inside = edge > 127
    length = edge.shape[1]
    columns = np.arange(round(.60 * ppm), length - round(.60 * ppm), max(1, round(.16 * ppm)))
    estimate = inside[:, columns].argmax(axis=0)
    reach_out, reach_in = round(2.4 * ppm), round(1.48 * ppm)
    offsets = np.arange(-reach_out, reach_in + 1)
    sampled = cv.cvtColor(preview(raw[:, :, :3]), cv.COLOR_BGR2LAB).astype(np.float32)
    sampled = cv.GaussianBlur(sampled, (0, 0), sigmaX=max(.9, .12 * ppm), sigmaY=.055 * ppm)
    rows = pad + estimate[:, None] + offsets
    profiles = sampled[rows, pad + columns[:, None]]
    if chromatic:
        profiles = profiles[:, :, 1:].copy()
    else:
        profiles[:, :, 0] *= .68
    tail = max(4, round(.45 * ppm))
    if source_coverage is None:
        outside = np.median(profiles[:, :tail], axis=1)
    else:
        # A compact TIFF can have less backing than the search window.
        # Start the background sample at the first pixel present in the TIFF.
        covered = np.rot90(source_coverage, turn)[rows, pad+columns[:, None]] != 0
        first_source = covered.argmax(axis=1)
        backing = np.minimum(first_source[:, None]+np.arange(tail), len(offsets)-1)
        outside = np.median(profiles[np.arange(len(columns))[:, None], backing], axis=1)
    # Search for a sustained change. Score its abruptness separately from
    # distance to the backing so a gradual cast shadow does not win by size.
    radius = max(2, round(.11 * ppm))
    candidates = np.arange(tail + radius, len(offsets) - 2*radius - tail)
    before = profiles[:, candidates - radius]
    after = profiles[:, candidates + radius]
    sustained = profiles[:, candidates + radius + tail]
    delta = np.linalg.norm(after - before, axis=2)
    pre_distance = np.linalg.norm(before - outside[:, None], axis=2)
    post_distance = np.linalg.norm(after - outside[:, None], axis=2)
    inner_distance = np.linalg.norm(sustained - outside[:, None], axis=2)
    plausible = (delta >= 5.5) & (post_distance >= 8) & (inner_distance >= 8) & (pre_distance < 16)
    if source_coverage is not None:
        plausible &= (covered[:, candidates+radius+tail]
                      & covered.any(axis=1)[:, None]
                      & (candidates-radius >= first_source[:, None]+tail)
                      & inside[:, columns].any(axis=0)[:, None])
    score = np.where(plausible, delta + .20*(post_distance - pre_distance) - .55*pre_distance, -1e6)
    if predicted is not None:
        distances = abs(rows[:, candidates] - pad - predicted[columns, None])
        plausible &= distances <= .42*ppm
        score = np.where(plausible, .16*score - distances, -1e6)
    if first_contact:
        # A printed boundary inside the sheet can be stronger than the paper
        # edge. Start where the profile still matches the backing and choose
        # the first sustained move away from it. The line fit still has to
        # verify the edge and both sides of any shoulder.
        plausible &= (pre_distance <= 8) & (post_distance - pre_distance >= 5)
        best = plausible.argmax(axis=1)
    else:
        best = score.argmax(axis=1)
    valid = plausible.any(axis=1)
    seen = columns[valid]
    y = rows[np.flatnonzero(valid), candidates[best[valid]]] - pad
    if len(seen) < .57 * len(columns) or (predicted is not None and
            min(np.mean(part) for part in np.array_split(valid, 10)) < .55):
        raise ValueError(f"Too little source evidence on {SIDES[turn]} ({len(seen)}/{len(columns)}).")
    return seen, y, length


def robust_line(x, y, ppm):
    centered = x - np.median(x)
    slope, intercept = np.polyfit(centered, y, 1)
    fit = least_squares(lambda p: p[0]*centered + p[1] - y, [slope, intercept],
                        loss="soft_l1", f_scale=.055*ppm).x
    return np.array([fit[0], fit[1]-fit[0]*np.median(x)])


def white_short_edge(aligned, reference_alpha, coverage, turn, pad, ppm):
    raw = np.rot90(aligned, turn)
    outline = np.rot90(reference_alpha, turn) > 127
    covered = np.rot90(coverage, turn) != 0
    length = outline.shape[1]
    x = np.arange(round(.07*length), round(.93*length), max(1, round(.34*ppm)))
    x = x[outline[:, x].any(axis=0)]
    if len(x) < 60 or x[-1]-x[0] < .79*length:
        raise ValueError('De korte witte papierrand heeft onvoldoende zichtbare punten.')
    seed = robust_line(x, outline[:, x].argmax(axis=0), ppm)
    slopes = np.linspace(-.006, .006, 21)
    offsets = np.arange(-round(.58*ppm), round(.70*ppm)+1)
    estimate = np.polyval(seed, x)+pad
    rows = np.rint(estimate+offsets[None, :, None]+slopes[:, None, None]*(x-length/2)).astype(int)
    outer = round(.75*ppm)
    delta = max(1, round(.09*ppm))
    if rows.min() < outer or rows.max()+outer >= raw.shape[0]:
        raise ValueError('De witte papierrand ligt te dicht bij de rand van de scan.')
    columns = x+pad
    colour = cv.cvtColor(preview(raw), cv.COLOR_BGR2LAB).astype(np.float32)
    colour = cv.GaussianBlur(colour, (0, 0), sigmaX=.38*ppm, sigmaY=.036*ppm)
    outside = colour[rows-outer, columns]
    inside = colour[rows+outer, columns]
    valid = covered[rows-outer, columns] & covered[rows+outer, columns]
    white = valid & (outside[:, :, :, 0] > 232) & (np.linalg.norm(outside[:, :, :, 1:]-128, axis=-1) < 8)
    shift = colour[rows+delta+1, columns] - colour[rows-delta, columns]
    strength = np.linalg.norm(shift, axis=-1)
    warm = inside[:, :, :, 2]-outside[:, :, :, 2]
    supported = white & (strength >= 1.55) & ((strength >= 5) | (warm >= .65))
    distributed = np.min([part.mean(axis=-1) for part in np.array_split(supported, 6, axis=-1)], axis=0)
    score = (np.minimum(strength, 8)+.20*np.clip(shift[:, :, :, 2], 0, 6)
             +.25*np.clip(warm, 0, 4)+.47*np.clip(shift[:, :, :, 0], 0, 10))
    evidence = np.mean(np.where(white, score, 0), axis=-1)
    evidence[(supported.mean(axis=-1) < .57) | (distributed < .30)] = -1
    best = np.unravel_index(evidence.argmax(), evidence.shape)
    if evidence[best] < 2.5:
        raise ValueError('De witte papierrand is niet over de hele lengte bevestigd.')
    # Prefer the inward side of a shadow only while distributed source evidence
    # remains close to the best measured paper edge.
    close = evidence >= .95*evidence[best]
    close &= offsets[None, :] <= offsets[best[1]]+.30*ppm
    deepest = np.flatnonzero(close.any(axis=0))[-1]
    chosen = (int(np.argmax(np.where(close[:, deepest], evidence[:, deepest], -1))), deepest)
    fitted = np.polyval(seed, np.arange(length))+offsets[deepest]+slopes[chosen[0]]*(np.arange(length)-length/2)
    y = rows[chosen]-pad
    use = supported[chosen]
    info = dict(ends={}, samples=int(use.sum()), median_error_px=None, p90_error_px=None,
                line=[float(seed[0]+slopes[chosen[0]]), float(fitted[0])],
                measurement='distributed contrast on a white backing',
                supported_fraction=float(use.mean()))
    return x[use], y[use], fitted, info


def measure_neutral_edge(aligned, coverage, turn, length, pad, ppm):
    """Find sustained departures from the pale backing near the provisional edge."""
    raw = np.rot90(aligned, turn)
    covered = np.rot90(coverage, turn) != 0
    columns = np.arange(round(.5*ppm), length-round(.5*ppm), max(1, round(.16*ppm)))
    short_side = turn in (1, 3)
    rows = pad + np.arange(-round(1.05*ppm), round((1.05 if short_side else 4.8)*ppm)+1)
    lab = cv.cvtColor(preview(raw[rows[0]:rows[-1]+1]), cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab, (0,0), sigmaX=max(1., .20*ppm), sigmaY=.04*ppm)
    lab[:, :, 0] *= .8
    profiles = lab[:, pad+columns].transpose(1,0,2)
    present = covered[rows[:, None], pad+columns].T
    radius = max(1, round(.105*ppm))
    span = max(3, round(.30*ppm))
    first = present.argmax(axis=1)
    baseline = first[:, None] + np.arange(max(3, round(.28*ppm)))
    background = np.median(profiles[np.arange(len(columns))[:, None],
                                    np.minimum(baseline, len(rows)-1)], axis=1)
    candidate = np.arange(radius+span, len(rows)-radius-span)
    before = profiles[:, candidate-radius]
    after = profiles[:, candidate+radius]
    external = profiles[:, candidate-radius-span]
    internal = profiles[:, candidate+radius+span]
    step = np.linalg.norm(after-before, axis=-1)
    prior = np.linalg.norm(before-background[:, None], axis=-1)
    neutral = np.linalg.norm(external-background[:, None], axis=-1)
    change = np.linalg.norm(internal-background[:, None], axis=-1)
    legal = present[:, candidate-radius-span] & present[:, candidate+radius+span]
    pale = (background[:, 0] >= .8*230) & (np.linalg.norm(background[:, 1:]-128, axis=1) <= 8)
    strength = np.minimum(step,18)+.16*np.minimum(change,16)-.46*prior
    options = (legal & pale[:, None] & (step >= 2.8) & (change >= 1.8)
               & (neutral <= 8) & (prior <= 14) & (strength > 0))
    score = np.where(options, strength, -1.)
    # A thin shadow or a printed line can give a larger peak. Prefer the
    # outer sustained transition among comparably supported peaks.
    best = (options & (score >= .68*score.max(axis=1, keepdims=True))).argmax(axis=1)
    measured = options.any(axis=1)
    x = columns[measured]
    y = rows[candidate[best[measured]]]-pad
    if short_side and len(x) >= .44*len(columns):
        baseline = robust_line(x, y, ppm)
        consistent = abs(y-np.polyval(baseline, x)) <= .35*ppm
        x, y = x[consistent], y[consistent]
    if (len(x) < (.44 if short_side else .62)*len(columns)
            or x.min() > .245*length or x.max() < .80*length):
        raise ValueError(f'The white {SIDES[turn]} edge lacks source support over its length.')
    return x, y, length


def fit_pale_straight_edge(aligned, coverage, turn, length, pad, ppm):
    """Confirm a faint short edge by the same colour transition in adjacent sections."""
    raw = np.rot90(aligned, turn)
    covered = np.rot90(coverage, turn) != 0
    columns = np.arange(round(.07*length), round(.93*length), max(1, round(.50*ppm)))
    reach = round(2.4*ppm)
    lab = cv.cvtColor(preview(raw[pad-reach:pad+reach+1, pad:pad+length]), cv.COLOR_BGR2LAB)
    lab = cv.GaussianBlur(lab.astype(np.float32), (0, 0), sigmaX=.66*ppm, sigmaY=.045*ppm)
    lab[:, :, 0] *= .8
    delta = max(1, round(.11*ppm))
    band = max(4, round(.36*ppm))
    offsets = np.arange(-round(1.40*ppm), round(1.50*ppm)+1)
    slopes = np.linspace(-.016, .016, 41)
    rows = np.rint(reach+offsets[None, :, None]+slopes[:, None, None]*(columns-length/2)).astype(int)
    within = (rows >= band) & (rows+band < len(lab))
    rows = np.clip(rows, band, len(lab)-band-1)
    native = rows + pad - reach
    valid = within & covered[native-band, pad+columns] & covered[native+band, pad+columns]
    outside = lab[rows-band, columns]
    before = lab[rows-delta, columns]
    after = lab[rows+delta, columns]
    inside = lab[rows+band, columns]
    pale = valid & (outside[:, :, :, 0] >= .8*232)
    pale &= np.linalg.norm(outside[:, :, :, 1:]-128, axis=-1) < 7

    def section_means(values):
        return np.array([section.mean(axis=2) for section in np.array_split(values, 8, axis=2)])

    # Average signed colour changes, so local texture and sensor noise
    # cancel instead of accumulating as apparent contrast.
    step = section_means(np.where(pale[..., None], after-before, 0))
    sustained = section_means(np.where(pale[..., None], inside-outside, 0))
    outside_change = section_means(np.where(pale, np.linalg.norm(before-outside, axis=-1), 0))
    strength = np.linalg.norm(step, axis=-1)
    change = np.linalg.norm(sustained, axis=-1)
    supported = ((section_means(pale) >= .70) & (strength >= .25) & (change >= .34)
                 & (outside_change <= np.maximum(.55, .45*change))
                 & ((step*sustained).sum(axis=-1) >= .62*strength*change))
    distributed = (supported.sum(axis=0) >= 7) & supported[:2].any(axis=0) & supported[-2:].any(axis=0)
    scores = np.where(supported, np.minimum(strength, 8)+.4*np.minimum(change, 9)-.5*outside_change, 0)
    evidence = np.where(distributed, scores.mean(axis=0), -1)
    best = np.unravel_index(evidence.argmax(), evidence.shape)
    if evidence[best] < .67:
        raise ValueError(f'The white {SIDES[turn]} edge lacks a continuous source transition.')
    slope = float(slopes[best[0]])
    intercept = float(offsets[best[1]]-slope*length/2)
    fitted = slope*np.arange(length)+intercept
    use = np.concatenate([section for section, measured in zip(np.array_split(columns, 8),
                                                               supported[:, best[0], best[1]]) if measured])
    return use, fitted[use], fitted, dict(ends={}, samples=len(use), line=[slope, intercept],
                                         measurement='distributed colour transition on a pale backing')


def fit_neutral_edge(aligned, coverage, reference, turn, pad, ppm, measure, fit_options):
    """Keep the original notch fit when it finds the paper, then try the weaker edge evidence."""
    if fit_options['allow_notches']:
        try:
            x, y, length = measure(turn)
            fitted, info = fit_edge(x, y, length, ppm, **fit_options)
            if info['ends']:
                return x, y, fitted, info
        except ValueError:
            pass
    length = reference.shape[1 if turn in (0,2) else 0]
    try:
        x, y, length = measure_neutral_edge(aligned, coverage, turn, length, pad, ppm)
    except ValueError:
        if fit_options['allow_notches']:
            raise
        return fit_pale_straight_edge(aligned, coverage, turn, length, pad, ppm)
    fitted, info = fit_edge(x, y, length, ppm, **fit_options)
    info['measurement'] = 'sustained transition from a pale neutral backing'
    return x, y, fitted, info


def fit_end(x, residual, length, ppm, *, seed=False, near_corner=False, short_ledge=False):
    """Fit a real shoulder, with an optional, independently supported tip bevel."""
    width = min(round((9 if near_corner else 56)*ppm), round(.37*length))
    valid = x < width
    x, y = x[valid], residual[valid]
    ledge_start, ledge_end = (.60, 1.26) if near_corner else ((1.3, 4.) if short_ledge else (7, 11))
    ledge_probe = (x > ledge_start*ppm) & (x < ledge_end*ppm)
    if ledge_probe.sum() < (3 if near_corner else 5) or np.median(y[ledge_probe]) < .58*ppm:
        return None
    depth = np.clip(np.median(y[ledge_probe]), .65*ppm, 4.5*ppm)
    smoothed = median_filter(y, size=3 if near_corner else 11, mode="nearest")
    search_start = 1.15 if near_corner else (4. if short_ledge else 8.)
    down = x[(x > search_start*ppm) & (smoothed < .5*depth)]
    if not len(down):
        return None
    minimum = .40 if near_corner else (2.5 if short_ledge else 5.)
    start = max(minimum*ppm, down[0] - ppm)
    end = min(width-ppm, down[0] + ppm)

    def shelf(params, u):
        height, left, run = params[:3]
        return height * np.clip((left+run-u)/run, 0, 1)

    minimum_fit = .20 if near_corner else (2. if short_ledge else 4.5)
    lower = [.55*ppm, max(minimum_fit*ppm, start-7*ppm), .48*ppm]
    upper = [4.6*ppm, min((3.5*ppm if near_corner else width-1.6*ppm), start+7*ppm), 5.2*ppm]
    if near_corner and (not lower[1] < start < upper[1] or end - start > upper[2]):
        return None
    fit = least_squares(lambda p: shelf(p,x)-y, [depth, start, end-start],
                        bounds=(lower,upper), loss="soft_l1", f_scale=.075*ppm)
    params = fit.x
    center = (x > params[1]+.18*params[2]) & (x < params[1]+.82*params[2])
    if center.sum() < 4 or (not seed and np.quantile(abs(fit.fun[center]), .8) > .21*ppm):
        return None
    # The outer few millimetres can contain a separate straight bevel.
    tip = x < min(10*ppm, params[1]-.7*ppm)
    raised = y[tip] - params[0]
    tx = x[tip]
    bevel = None
    outer_tip = tx < 3*ppm
    if not near_corner and not short_ledge and tip.sum() >= 12 and outer_tip.any() and np.median(raised[outer_tip]) > .24*ppm:
        def tip_profile(p, u):
            return np.maximum(0, p[0] * (1-u/p[1]))
        f = least_squares(lambda p: tip_profile(p,tx)-raised, [.8*ppm,6*ppm],
                          bounds=([.16*ppm,1.8*ppm],[3.1*ppm,10*ppm]),loss="soft_l1",f_scale=.07*ppm)
        sloped = tx < .82*f.x[1]
        if sloped.sum() >= 8 and f.x[0] > .32*ppm and np.quantile(abs(f.fun[sloped]),.85) < .12*ppm:
            bevel = f.x
    predicted = shelf(params, x)
    if bevel is not None:
        predicted += tip_profile(bevel, x)
    deviation = abs(predicted-y)
    # Contrasting artwork can make a few neighbouring source columns pick
    # a print transition instead of the edge. Require both ledges and
    # the diagonal to agree independently with the fitted shape.
    groups = (x <= params[1], center, x >= params[1]+params[2])
    if not seed and ((near_corner and any(g.sum() < 3 for g in groups)) or np.quantile(deviation, .90) > .37*ppm
                     or any(g.any() and np.median(deviation[g]) > .16*ppm for g in groups)):
        raise ValueError("The fitted shoulder does not follow the observed paper.")
    return params, bevel


def fit_edge(seen, observed, length, ppm, *, allow_notches, seed=False, near_corner=False):
    core = (seen >= .32*length) & (seen <= .68*length)
    if core.sum() < 25:
        raise ValueError("The straight centre of the edge was not measured.")
    base = robust_line(seen[core], observed[core], ppm)
    positions = np.arange(length)
    fitted = np.polyval(base, positions)
    residual = observed - np.polyval(base, seen)
    ends = {}
    if allow_notches:
        for end in ("start", "end"):
            x, y = (seen, residual) if end == "start" else (length-1-seen[::-1], residual[::-1])
            try:
                model = fit_end(x, y, length, ppm, seed=seed)
            except ValueError as long_error:
                model = fit_end(x, y, length, ppm, seed=seed, short_ledge=True)
                if model is None:
                    raise long_error
            if model is None:
                model = fit_end(x, y, length, ppm, seed=seed, short_ledge=True)
            if model is None and near_corner:
                model = fit_end(x, y, length, ppm, seed=seed, near_corner=True)
            if model is not None:
                (height,start,run), bevel = model
                u = positions if end == 'start' else length-1-positions
                fitted += height*np.clip((start+run-u)/run,0,1)
                if bevel is not None:
                    fitted += np.maximum(0,bevel[0]*(1-u/bevel[1]))
                ends[end] = dict(shoulder=[float(height),float(start),float(run)],
                                 tip=None if bevel is None else list(map(float,bevel)))
    # Verify paper observations against the entire fitted edge, including both
    # flanks. Compare the model before applying the common inset.
    errors = observed - fitted[seen]
    agreement = abs(errors) <= .34*ppm
    if not seed and (agreement.mean() < .90 or min(s.mean() for s in np.array_split(agreement, 10)) < .64):
        raise ValueError(f"The fitted edge lacks distributed evidence ({agreement.mean():.2f}; "
                         f"weakest section {min(s.mean() for s in np.array_split(agreement, 10)):.2f}).")
    return fitted, dict(ends=ends, samples=len(seen), median_error_px=float(np.median(abs(errors))),
                        p90_error_px=float(np.quantile(abs(errors),.90)), line=base.tolist())


def inset_profile(length, info, inset, *, pad=0):
    """Offset each line and intersect its neighbours to keep the cut continuous."""
    breaks = {0., float(length-1)}
    for name, end in info["ends"].items():
        _, start, run = end["shoulder"]
        local_breaks = [start, start+run]
        if end["tip"] is not None:
            local_breaks.append(end["tip"][1])
        breaks.update(x if name == "start" else length-1-x for x in local_breaks)
    x = np.array(sorted(breaks))
    y = np.polyval(info["line"], x)
    for name, end in info["ends"].items():
        u = x if name == "start" else length-1-x
        height, start, run = end["shoulder"]
        y += height*np.clip((start+run-u)/run,0,1)
        if end["tip"] is not None:
            height, width = end["tip"]
            y += np.maximum(0,height*(1-u/width))
    slopes = np.diff(y)/np.diff(x)
    shifted = inset*np.hypot(1.,slopes)
    inset_x = x.copy()
    inset_y = y.copy()
    inset_y[0] += shifted[0]
    inset_y[-1] += shifted[-1]
    # Algebraically equivalent to intersecting the offset lines, including
    # the parallel-line limit. Evaluated at the original corner coordinates.
    delta_x = -inset*(slopes[:-1]+slopes[1:]) / (np.hypot(1.,slopes[:-1])+np.hypot(1.,slopes[1:]))
    inset_x[1:-1] += delta_x
    inset_y[1:-1] += slopes[:-1]*delta_x+shifted[:-1]
    if np.any(np.diff(inset_x) <= 0):
        raise ValueError("The offset outline overlaps at a corner.")
    samples = np.arange(-pad,length+pad)
    profile = np.interp(samples,inset_x,inset_y)
    # The source can extend beyond the positional reference. Continue the
    # terminal segment until it meets the adjacent side, including bevels.
    before = samples < inset_x[0]
    after = samples > inset_x[-1]
    profile[before] = inset_y[0] + slopes[0]*(samples[before]-inset_x[0])
    profile[after] = inset_y[-1] + slopes[-1]*(samples[after]-inset_x[-1])
    return profile


def rounded_hinge(x, radius):
    eased = np.square(np.clip(x + radius, 0, 2 * radius)) / (4 * radius)
    return eased + np.maximum(x - radius, 0)


def rounded_shoulder(x, parameters):
    height, start, run, round_start, round_end, lower = parameters
    upper_hinge = rounded_hinge(x - start, round_start * run)
    lower_hinge = rounded_hinge(x - start - run, round_end * run)
    return height - (height - lower) / run * (upper_hinge - lower_hinge)


def fit_rounded_end(x, y, shoulder, ppm):
    height, start, run = shoulder
    local = (x > start - 1.15 * ppm) & (x < start + run + 1.15 * ppm)
    x, y = x[local], y[local]
    if len(x) < 22 or np.max(np.diff(x), initial=0) > .3 * ppm:
        return None
    train = np.arange(len(x)) % 3 != 1
    bounds = ([height - .43*ppm, start - .7*ppm, .66*run, .04, .04, -.35*ppm],
              [height + .43*ppm, start + .7*ppm, 1.35*run, .41, .41, .35*ppm])
    candidate = least_squares(lambda p: rounded_shoulder(x[train], p) - y[train],
                              [height, start, run, .18, .18, 0.], bounds=bounds,
                              loss='soft_l1', f_scale=.055*ppm).x
    # Hold out source samples so the curved model must predict the edge.
    old_shape = height*np.clip((start+run-x)/run,0,1)
    new_shape = rounded_shoulder(x, candidate)
    old_error = np.median(abs(y[~train]-old_shape[~train]))
    new_error = np.median(abs(y[~train]-new_shape[~train]))
    rounded_pixels = candidate[2]*candidate[3:5]
    if (new_error >= min(.8 * old_error, old_error - .15)
            or max(rounded_pixels) < .17 * ppm
            or np.quantile(abs(y - new_shape), .90) > .18*ppm):
        return None
    return candidate


def oriented_observations(side, measurements, length, line):
    seen, observations = measurements
    residual = observations - np.polyval(line,seen)
    if side == 'end':
        return length-1-seen[::-1],residual[::-1]
    return seen,residual


def rounded_cut(cut, length, info, measurements, ppm, pad, colour_measurements, *, inset_mm=.38):
    positions = np.arange(-pad, length+pad)
    raw_line = np.polyval(info['line'], positions)
    for side, details in info['ends'].items():
        seen_u, observed_y = oriented_observations(side,measurements,length,info['line'])
        height, start, _ = details['shoulder']
        ledge = (seen_u > start-.95*ppm) & (seen_u < start-.24*ppm)
        measurements_disagree = np.any(ledge) and abs(np.median(observed_y[ledge])-height)>.21*ppm
        if colour_measurements is not None and measurements_disagree:
            seen_u,observed_y = oriented_observations(side,colour_measurements,length,info['line'])
        parameters = fit_rounded_end(seen_u, observed_y, details['shoulder'], ppm)
        if parameters is None:
            continue
        _, start, run, r1, r2, _ = parameters
        local_x = positions if side=='start' else length-1-positions
        raw_shape = raw_line + rounded_shoulder(local_x, parameters)
        slope = np.gradient(raw_shape)
        # Keep the same clearance across the joins and their straight flanks.
        inset = inset_mm*ppm
        norm = np.hypot(1., slope)
        offset_x = positions - inset*slope/norm
        offset_y = raw_shape + inset/norm
        target = np.interp(positions, offset_x, offset_y)
        # Ease small differences in ledge height over a long stretch of paper.
        # The short transition itself comes entirely from the rounded model.
        begin = start-r1*run-.52*ppm
        finish = start+run+r2*run+.52*ppm
        window = np.clip(np.minimum(local_x-begin, finish-local_x)/(8.*ppm)+1,0,1)
        window = window**2*(3-2*window)
        cut += window*(target-cut)
        details['rounding_half_width_mm'] = (run*np.array([r1,r2])/ppm).tolist()
    return cut


def colour_rounding(measure, side, original, info, ppm, pad, *, near_corner=False):
    # A fold shadow may obscure the radius in luminance. Independently fit
    # the chromatic paper edge and accept it only for the same notch geometry.
    try:
        x, y, length = measure(side, chromatic=True)
        fitted, candidate = fit_edge(x, y, length, ppm, allow_notches=True, near_corner=near_corner)
    except ValueError:
        return None
    if candidate['ends'].keys() != info['ends'].keys() or np.max(abs(fitted-original)) > .52*ppm:
        return None
    cut = inset_profile(length, candidate, .38*ppm, pad=pad)
    cut = rounded_cut(cut, length, candidate, (x, y), ppm, pad, None)
    if all('rounding_half_width_mm' in end for end in candidate['ends'].values()):
        return cut, candidate, dict(x=x.tolist(), y=y.tolist(), fit=fitted.tolist())
    return None


def print_preserving_cut(aligned, turn, fitted, pad, ppm):
    """Find a minimal clean inset along a straight edge that carries print."""
    length = len(fitted)
    rotated = np.rot90(aligned, turn)
    lab = cv.cvtColor(preview(rotated),cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab,(0,0),sigmaX=.178*ppm,sigmaY=.032*ppm)
    gap = round(1.45*ppm)
    columns = np.arange(gap,length-gap,max(1,round(.13*ppm)))
    depth = np.arange(-round(1.06*ppm),round(1.7*ppm)+1)
    rows = np.rint(fitted[columns]).astype(int)[:,None]+pad+depth
    strip = lab[rows,pad+columns[:,None]]
    outside = np.median(strip[:,depth < -.65*ppm],axis=1)
    ink_in = (depth > .5*ppm) & (depth < .73*ppm)
    inside = np.median(strip[:,(depth > .60*ppm) & (depth < 1.18*ppm)],axis=1)
    near = np.median(strip[:,ink_in,0],axis=1)
    ink = (near < outside[:,0]-58) & (inside[:,0] < outside[:,0]-58)
    chunks = np.array_split(np.arange(len(columns)),12)
    if sum(np.mean(ink[chunk]) > .45 for chunk in chunks) < 2:
        return None
    strip[:,:,0] *= .2
    outside[:,0] *= .2
    inside[:,0] *= .2
    direction = inside-outside
    length_squared = np.sum(direction**2,axis=1)
    fraction = np.sum((strip-outside[:,None])*direction[:,None],axis=2)/np.maximum(1,length_squared[:,None])
    compatible = fraction > .32
    compatible[:,:-2] &= compatible[:,1:-1] & compatible[:,2:]
    compatible &= (depth >= -.14*ppm) & (depth <= .56*ppm)
    good = compatible.any(axis=1) & (length_squared > 11**2)
    if min(np.mean(good[chunk]) for chunk in chunks) < .80:
        return None
    first = depth[compatible.argmax(axis=1)]
    anchors = [np.mean(columns[chunk]) for chunk in chunks]
    observations = [np.quantile(first[chunk][good[chunk]], .83) for chunk in chunks]
    slope, intercept = np.polyfit(anchors,observations,1)
    positions = np.arange(-pad,length+pad)
    inset = np.clip(positions*slope + intercept+.065*ppm,.15*ppm,.38*ppm)
    if np.median(inset[pad+columns[ink]]) >= .32*ppm:
        return None
    return inset


def remaining_shadow_cut(aligned, covered, turn, cut, pad, ppm):
    """Move a straight cut onto the recovered paper surface if it still crosses a shadow."""
    length = len(cut)-2*pad
    gap = round(2.2*ppm)
    columns = np.arange(gap, length-gap, max(1, round(.25*ppm)))+pad
    if len(columns) < 120:
        return None
    depth = np.arange(-round(1.02*ppm), round(1.82*ppm)+1)
    rows = np.rint(cut[columns]).astype(int)[:, None]+pad+depth
    rotated = np.rot90(aligned, turn)
    if rows.min() < 0 or rows.max() >= rotated.shape[0]:
        return None
    in_source = np.rot90(covered, turn)[rows, columns[:, None]] != 0
    first, last = rows.min(), rows.max()+1
    luma = cv.cvtColor(preview(rotated[first:last]), cv.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    luma = cv.GaussianBlur(luma, (0, 0), sigmaX=.17*ppm, sigmaY=.036*ppm)
    profiles = luma[rows-first, columns[:, None]]

    outside = np.median(profiles[:, depth <= -.72*ppm], axis=1)
    at_cut = np.mean(profiles[:, (depth >= 0) & (depth <= round(.08*ppm))], axis=1)
    inside = np.median(profiles[:, (depth >= .65*ppm) & (depth <= 1.28*ppm)], axis=1)
    trough_band = (depth >= -.44*ppm) & (depth <= .26*ppm)
    trough_depth = depth[trough_band][profiles[:, trough_band].argmin(axis=1)]
    trough = profiles[:, trough_band].min(axis=1)
    # A cast shadow darkens the backing before the bright paper face rises out
    # of it. Require that approach as well as a dip and a sustained recovery.
    shoulder = trough_depth[:, None]-np.arange(round(.25*ppm), round(.40*ppm)+1)
    samples = np.arange(len(columns))[:, None]
    shoulder_level = np.median(profiles[samples, shoulder-depth[0]], axis=1)
    gradient = profiles[:, 2:]-profiles[:, :-2]
    middle = depth[1:-1]
    search = ((middle > trough_depth[:, None]) & (middle >= -.25*ppm) & (middle <= .55*ppm))
    peak = np.where(search, gradient, -1).argmax(axis=1)
    after = middle[peak, None]+np.arange(round(.13*ppm), round(.30*ppm)+1)
    recovered = np.median(profiles[samples, after-depth[0]], axis=1)
    stable = profiles >= (trough+.90*(recovered-trough))[:, None]
    stable[:, :-2] &= stable[:, 1:-1] & stable[:, 2:]
    stable &= (depth > middle[peak, None]) & (depth <= .85*ppm)
    found = (in_source.all(axis=1) & stable.any(axis=1) & (outside > trough+23)
             & (outside > shoulder_level+8) & (shoulder_level > trough+14)
             & (recovered > trough+30) & (inside > at_cut+14)
             & (gradient[np.arange(len(columns)), peak] > 12))
    chunks = np.array_split(np.arange(len(columns)), 12)
    if found.mean() < .80 or min(found[chunk].mean() for chunk in chunks) < .40:
        return None
    extra = depth[stable.argmax(axis=1)]
    anchors = [np.mean(columns[chunk]) for chunk in chunks]
    measurements = [np.median(extra[chunk][found[chunk]]) for chunk in chunks]
    slope, intercept = robust_line(np.array(anchors), np.array(measurements), ppm)
    proposed = np.arange(len(cut))*slope+intercept
    if (np.max(abs(np.asarray(measurements)-np.polyval((slope, intercept), anchors))) > .19*ppm
            or proposed[pad:pad+length].min() < 0 or proposed.max() > .53*ppm):
        return None
    return cut+np.maximum(0, proposed), dict(support=float(found.mean()),
                                             extra_mm=(proposed[[pad, pad+length-1]]/ppm).tolist())


def unprinted_rim_cut(aligned, covered, turn, cut, pad, ppm):
    """Trim a confirmed light paper rim with one straight line outside the ink."""
    rotated = np.rot90(aligned, turn)
    length = len(cut) - 2*pad
    gap = round(.9*ppm)
    columns = np.arange(gap, length-gap, max(1, round(.10*ppm)))+pad
    if len(columns) < 120 or ppm < 10:
        return None
    depth = np.arange(-round(ppm), round(1.2*ppm)+1)
    centers = np.rint(cut[columns]).astype(int)
    rows = centers[:, None]+pad+depth
    first, last = rows.min(), rows.max()+1
    if first < 0 or last > rotated.shape[0]:
        return None
    source_present = np.rot90(covered, turn)[rows, columns[:, None]].all(axis=1)
    lab = cv.cvtColor(preview(rotated[first:last]), cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab, (0, 0), sigmaX=.22*ppm, sigmaY=max(.5, .026*ppm))
    profiles = lab[rows-first, columns[:, None]]
    luma = profiles[:, :, 0]
    ink_level = np.median(luma[:, depth >= round(.73*ppm)], axis=1)
    dark_ink = np.quantile(luma[:, depth >= round(.67*ppm)], .8, axis=1) < 113
    backing = np.median(profiles[:, depth <= -.80*ppm], axis=1)
    backing_chroma = np.linalg.norm(backing[:, 1:]-128, axis=1)

    # Confirm the sequence from coloured backing through its shadow to a
    # pale, nearly neutral rim, then a sustained dark printed surface.
    candidates = np.flatnonzero((depth >= -.12*ppm) & (depth <= .58*ppm))
    look_back = np.arange(1, round(.18*ppm)+1)
    crest_window = candidates[:, None]-look_back
    crest = candidates[None, :]-look_back[luma[:, crest_window].argmax(axis=2)]
    index = np.arange(len(columns))[:, None]
    paper_light = luma[index, crest]
    paper_chroma = np.linalg.norm(profiles[index, crest, 1:]-128, axis=2)
    shadow = np.minimum.accumulate(luma, axis=1)[index, crest-2]
    ink_limit = ink_level[:, None]+.22*(paper_light-ink_level[:, None])
    sustain = max(2, round(.10*ppm))
    dark_after = np.maximum.reduce([luma[:, candidates+i] for i in range(sustain+1)])
    drop = np.maximum(luma[:, candidates-1], luma[:, candidates-2])-luma[:, candidates+1]
    confirmed = ((paper_light >= 139) & (paper_light-ink_level[:, None] >= 80)
                 & (shadow <= paper_light-41) & (shadow <= backing[:, 0, None]-18)
                 & (paper_chroma <= .76*backing_chroma[:, None]+1)
                 & (dark_after <= ink_limit) & (drop >= 28)
                 & (luma[:, candidates+round(.21*ppm)] <= ink_limit+12))
    supported = source_present & dark_ink & (backing_chroma >= 9) & confirmed.any(axis=1)
    if supported.mean() < .95 or min(p.mean() for p in np.array_split(supported, 12)) < .88:
        return None

    samples = np.flatnonzero(supported)
    chosen = confirmed[samples].argmax(axis=1)
    at = candidates[chosen]
    before = luma[samples, at-1]
    step = np.maximum(1, before-luma[samples, at])
    between = np.clip((before-ink_limit[samples, chosen])/step, 0., 1.)
    x = columns[samples]
    ink_start = centers[samples]+depth[at]-1+between
    line = robust_line(x, ink_start, ppm)
    error = np.polyval(line, x)-ink_start
    if np.quantile(abs(error), .95) > .065*ppm or abs(error).max() > .12*ppm:
        return None
    # Keep the entire anti-aliased cut outside every measured ink boundary.
    margin = max(0., error.max()) + max(.5, .023*ppm)
    proposed = np.polyval(line, np.arange(len(cut)))-margin
    movement = proposed[pad:pad+length]-cut[pad:pad+length]
    if movement.min() < 0 or movement.max() > .45*ppm:
        return None
    return proposed, dict(support=float(supported.mean()),
                          extra_mm=(movement[[0, -1]]/ppm).tolist())


def glyphs_near_cut(aligned, fitted, pad, ppm, inset):
    """Find several glyphs close enough to the measured bottom to need more paper."""
    raw = np.rot90(aligned, 2)
    width = len(fitted)
    depth = np.arange(round(.07*ppm), round(2.4*ppm))
    columns = np.arange(width)
    rows = np.rint(fitted).astype(int)[None, :] + pad + depth[:, None]
    if rows.min() < 0 or rows.max() >= raw.shape[0]:
        return False
    sample = raw[rows, pad+columns]
    gray = cv.cvtColor(preview(sample), cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (3, 3), .80)
    size = 2*round(.24*ppm)+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    for op in (cv.MORPH_BLACKHAT, cv.MORPH_TOPHAT):
        ink = np.uint8(cv.morphologyEx(gray, op, kernel) > 27)
        _, _, boxes, _ = cv.connectedComponentsWithStats(ink)
        x, y, w, h, area = boxes[1:].T
        near = ((y + depth[0] <= inset + .23*ppm) & (y + h + depth[0] > inset + .15*ppm)
                & (w >= .11*ppm) & (w <= 1.15*ppm) & (h >= .22*ppm)
                & (h <= 1.5*ppm) & (area >= .028*ppm**2))
        if np.count_nonzero(near) >= 4 and np.ptp(x[near]) >= 2.5*ppm:
            return True
    return False


def paper_face_offsets(aligned, covered, turn, cut, pad, ppm):
    """Measure the sustained change from backing to paper near the proposed cut."""
    raw = np.rot90(aligned, turn)
    margin = round(2.2*ppm)
    length = len(cut)-2*pad
    x = np.arange(margin, length-margin, max(1, round(.21*ppm)))
    depth = np.arange(-round(1.45*ppm), round(1.50*ppm)+1)
    base = np.rint(cut[x+pad]).astype(int)
    rows = base[:, None]+pad+depth
    lo, hi = rows.min(), rows.max()+1
    if lo < 0 or hi > raw.shape[0]:
        empty = np.zeros(len(x))
        return x, empty, empty.astype(bool), empty, empty.astype(bool)
    present = np.rot90(covered, turn)[rows, x[:, None]+pad].all(axis=1)
    lab = cv.cvtColor(preview(raw[lo:hi]), cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab, (0, 0), sigmaX=.22*ppm, sigmaY=.036*ppm)
    lab[:, :, 0] *= .60
    strip = lab[rows-lo, x[:, None]+pad]
    backing = np.median(strip[:, depth < -.87*ppm], axis=1)
    paper = np.median(strip[:, depth > .88*ppm], axis=1)
    difference = paper-backing
    contrast = np.linalg.norm(difference, axis=1)
    position = np.sum((strip-backing[:, None])*difference[:, None], axis=2)
    position /= np.maximum(1, contrast[:, None]**2)
    level = .68
    sustained = position >= level-.10
    sustained[:, :-3] &= sustained[:, 1:-2] & sustained[:, 2:-1] & sustained[:, 3:]
    crossing = (position[:, 1:] >= level) & (position[:, :-1] < level) & sustained[:, 1:]
    crossing &= (depth[1:] >= -.93*ppm) & (depth[1:] <= .75*ppm)
    a = crossing.argmax(axis=1)
    ids = np.arange(len(x))
    below = position[ids, a]
    rise = position[ids, a+1]-below
    passage = depth[a]+np.clip((level-below)/np.maximum(.04, rise), 0, 1)
    supported = present & crossing.any(axis=1) & (contrast >= 16) & (rise >= .04)
    step = max(1, round(.085*ppm))
    steps = depth[step:-step]
    delta = strip[:, 2*step:]-strip[:, :-2*step]
    strength = np.linalg.norm(delta, axis=2)
    towards_paper = position[:, 2*step:]-position[:, :-2*step] > .13
    strength = np.where(towards_paper & (abs(steps) <= .74*ppm), strength, 0.)
    peak = strength.argmax(axis=1)
    sharp = present & (strength[ids, peak] >= 11.)
    return x, base+passage-cut[x+pad], supported, base+steps[peak]-cut[x+pad], sharp


def recovery_crosses_notch_backing(aligned, covered, turn, cut, recovered, ends, pad, ppm):
    """Check that extending the straight runs did not uncover backing at a shoulder."""
    length = len(cut)-2*pad
    x, face, supported, _, _ = paper_face_offsets(aligned, covered, turn, recovered, pad, ppm)
    recovered_depth = cut[x+pad]-recovered[x+pad]
    for end, details in ends.items():
        _, start, run = details['shoulder']
        u = x if end == 'start' else length-1-x
        shoulder = (u >= start+.20*run) & (u <= start+.90*run)
        outside = (supported & (face > .12*ppm) & (recovered_depth > .12*ppm)
                   & (face-recovered_depth <= .09*ppm))
        if shoulder.sum() >= 5 and outside[shoulder].mean() >= .65:
            return True
    return False


def refit_recovered_notch(u, positions, recovered, measured, offsets, valid, shoulder, ppm):
    """Reconnect the measured shoulder to the two already verified straight runs."""
    _, start, run = shoulder
    finish = start + run
    local = valid & (u > start-.64*ppm) & (u < finish+2.*ppm)
    outer = (positions > start-2.*ppm) & (positions < start-.65*ppm)
    inner = (positions > finish+1.9*ppm) & (positions < finish+3.2*ppm)
    if min(local.sum(), outer.sum(), inner.sum()) < 12:
        return None
    outer_line = np.polyfit(positions[outer], recovered[outer], 1)
    inner_line = np.polyfit(positions[inner], recovered[inner], 1)

    def profile(parameters, x):
        begin, span, r1, r2 = parameters
        weight = rounded_shoulder(x, (1., begin, span, r1/span, r2/span, 0.))
        return weight*np.polyval(outer_line, x) + (1.-weight)*np.polyval(inner_line, x)

    x = u[local]
    observed = measured[local]+offsets[local]
    train = np.arange(len(x)) % 3 != 1
    # Keep a narrow clearance into the paper and use held-out scan samples
    # to reject large trims or an improvement confined to the fitted points.
    initial = [start, run, .18*ppm, .18*ppm]
    bounds = ([start-.75*ppm, .76*run, .04*ppm, .04*ppm],
              [start+.75*ppm, 1.60*run, .55*ppm, .55*ppm])
    fit = least_squares(lambda p: profile(p, x[train])-observed[train]-.055*ppm,
                        initial, bounds=bounds, f_scale=.09*ppm, loss='soft_l1')
    err = profile(fit.x, x)-observed
    prior_error = np.quantile(abs(offsets[local][~train]), .8)
    if (np.quantile(abs(err[~train]), .8) >= min(.21*ppm, .65*prior_error)
            or np.quantile(err, .10) < -.09*ppm):
        return None
    extent = np.minimum(positions-(start-1.10*ppm), finish+2.55*ppm-positions)
    blend = np.clip(extent/(.28*ppm), 0, 1)
    diff = profile(fit.x, positions)-recovered
    joins = (blend > 0) & (blend < 1)
    if np.max(abs(diff[joins]), initial=0) > .095*ppm:
        return None
    return recovered + blend**2*(3.-2.*blend)*diff


def refine_cut_to_paper(aligned, covered, turn, cut, info, pad, ppm, *, protect_print, max_shift_mm=.67):
    """Use distributed raw evidence to recover clean paper or correct a misplaced line."""
    x, offsets, supported, peak_offsets, sharp = paper_face_offsets(aligned, covered, turn, cut, pad, ppm)
    length = len(cut)-2*pad
    positions = np.arange(-pad, length+pad)
    main = np.ones(len(x), dtype=bool)
    flaps = []
    for end, details in info['ends'].items():
        height, start, run = details['shoulder']
        u = x if end == 'start' else length-1-x
        main &= u > start+run+1.25*ppm
        outer = details['tip'][1]+.9*ppm if details['tip'] is not None else .9*ppm
        shelf = (u < start-1.25*ppm) & (u > outer)
        along = positions if end == 'start' else length-1-positions
        blend = np.clip((start+run-along)/run, 0, 1)
        flaps.append((shelf, blend**2*(3-2*blend)))

    seen = x[main & supported]
    measured = offsets[main & supported]
    sectors = np.array([part.mean() for part in np.array_split(supported[main], 7)])
    if (len(seen) < 70 or min(sectors[0], sectors[-1]) < .46
            or np.count_nonzero(sectors >= .39) < 5):
        return None
    line = robust_line(seen, measured, ppm)
    residual = measured-np.polyval(line, seen)
    if np.quantile(abs(residual), .82) > .18*ppm:
        return None
    # Keep a light clearance past the transition and use a single line for
    # each straight run. Nearby print or a fibre must not create little steps.
    clearance = (.072 if turn in (1, 3) else .04)*ppm
    intercept = np.quantile(residual, .72)+clearance
    if not protect_print and abs(line[0]) >= .0032:
        sharp_main = sharp & main
        strength = [part.mean() for part in np.array_split(sharp[main], 7)]
        if min(strength) >= .53:
            measured_line = robust_line(x[sharp_main], peak_offsets[sharp_main], ppm)
            errors = peak_offsets[sharp_main]-np.polyval(measured_line, x[sharp_main])
            if (abs(measured_line[0]-line[0]) <= .0030
                    and np.quantile(abs(errors), .82) < .16*ppm):
                # The peak of the transition gives a second estimate of the
                # angle when broad dark and light areas biased the first fit.
                line = measured_line
                intercept = np.quantile(errors, .82)+.085*ppm
                residual = measured-np.polyval(line, seen)
    corrected = np.polyval(line, positions)+intercept
    for shelf, blend in flaps:
        valid = shelf & supported
        if valid.sum() < max(7, .38*shelf.sum()):
            return None
        step = np.quantile(offsets[valid]-np.polyval(line, x[valid]), .72)+clearance-intercept
        if abs(step) > .65*ppm:
            return None
        corrected += step*blend

    on_page = corrected[pad:pad+length]
    main_shift = corrected[pad+seen]
    if np.max(abs(on_page)) > max_shift_mm*ppm:
        return None
    if protect_print:
        if np.max(on_page) > .14*ppm or np.median(main_shift) > (-.04 if turn==2 else -.20)*ppm:
            return None
        if turn in (1, 3) and min(sectors) < .85:
            return None
    else:
        # A normal margin alone is no reason to replace an established cut.
        # Require a distributed slope error with supported backing inside it.
        if (abs(line[0]) < .0032 or np.max(main_shift) < .045*ppm
                or np.min(main_shift) > -.18*ppm
                or np.quantile(abs(residual), .82) > .67*np.quantile(abs(measured-np.median(measured)), .82)):
            return None
    recovered = cut+corrected
    adjusted = []
    for end, details in info['ends'].items():
        if not recovery_crosses_notch_backing(
                aligned, covered, turn, cut, recovered, {end: details}, pad, ppm):
            continue
        x, face, supported, _, _ = paper_face_offsets(aligned, covered, turn, recovered, pad, ppm)
        station = x if end == 'start' else length-1-x
        along = positions if end == 'start' else length-1-positions
        fixed = refit_recovered_notch(station, along, recovered, recovered[x+pad], face,
                                     supported, details['shoulder'], ppm)
        if fixed is None:
            return None
        recovered = fixed
        adjusted.append(end)
    shifts = (recovered-cut)[pad:pad+length]
    if adjusted and protect_print and np.max(shifts) > .14*ppm:
        return None
    notes = dict(samples=len(seen), slope_delta=float(line[0]),
                 shift_mm=[float(shifts.min()/ppm),float(shifts.max()/ppm)])
    if adjusted:
        notes['refitted_shoulders'] = adjusted
    return recovered, notes


def crop_to_measured_edges(source, reference, dpi, *, mixed_backing, near_corner=False, white_backing=False, protect_bottom_print=False):
    # The reference is a provisional silhouette from this same scan. Every
    # final cutting line still needs independent evidence in the native TIFF.
    ppm = dpi / 25.4
    h, w = reference.shape[:2]
    pad = round(4.4*ppm)
    m, count, residual = registration(source, reference)
    placement = np.float64([[1,0,pad],[0,1,pad],[0,0,1]]) @ m
    size = (w+2*pad,h+2*pad)
    aligned = cv.warpPerspective(source[:, :, :3],placement,size,flags=cv.INTER_CUBIC)
    covered = cv.warpPerspective(np.ones(source.shape[:2], np.uint8), placement, size,
                                 flags=cv.INTER_NEAREST)
    covered = cv.erode(covered, np.ones((5, 5), np.uint8))
    measure = partial(measure_edge, aligned, reference[:, :, 3], pad=pad, ppm=ppm,
                      source_coverage=covered)
    fits = []
    diagnostics = dict(registration_points=count, registration_median_px=residual, edges={})
    if white_backing:
        diagnostics['white_backing'] = True
    edges = {}
    for turn, name in enumerate(SIDES):
        fit_options = dict(allow_notches=turn in (0, 2), near_corner=near_corner)
        if white_backing:
            seen, observed, fitted, info = fit_neutral_edge(aligned, covered, reference, turn, pad, ppm,
                                                            measure, fit_options)
            diagnostics['edges'][name] = info
            edges[name] = dict(x=seen.tolist(), y=observed.tolist(), fit=fitted.tolist())
            fits.append(fitted)
            continue
        try:
            seen, observed, length = measure(turn)
        except ValueError as error:
            if not (mixed_backing and turn in (1, 3)):
                raise
            try:
                seen, observed, fitted, info = white_short_edge(aligned, reference[:,:,3], covered, turn, pad, ppm)
            except ValueError as white_error:
                raise ValueError(f'{name}: {white_error} (first pass: {error})') from white_error
            diagnostics['edges'][name] = info
            edges[name] = dict(x=seen.tolist(), y=observed.tolist(), fit=fitted.tolist())
            fits.append(fitted)
            continue
        try:
            fitted, info = fit_edge(seen, observed, length, ppm, **fit_options)
        except ValueError as initial_error:
            # When a shadow or print supplies a second candidate, measure
            # again near the independently fitted edge. Candidate points
            # still have to pass the same raw contrast checks.
            seed, _ = fit_edge(seen, observed, length, ppm, seed=True, **fit_options)
            attempts = ((dict(predicted=seed), None),
                        (dict(predicted=seed, chromatic=True), 'backing chroma'),
                        (dict(first_contact=True), 'first sustained transition from the backing'))
            for options, measurement in attempts:
                try:
                    seen, observed, length = measure(turn, **options)
                    fitted, info = fit_edge(seen, observed, length, ppm, **fit_options)
                    if measurement:
                        info['measurement'] = measurement
                    break
                except ValueError as error:
                    retry_error = error
            else:
                raise ValueError(f"{name}: {retry_error} (first pass: {initial_error})") from retry_error
        diagnostics['edges'][name] = info
        edges[name] = dict(x=seen.tolist(), y=observed.tolist(), fit=fitted.tolist())
        fits.append(fitted)
    # Both long sides must find the same physical fold-end. A mismatch is
    # evidence of an incomplete leaf or an ambiguous paper transition.
    upper = set(diagnostics["edges"]["top"]["ends"])
    lower = set(diagnostics["edges"]["bottom"]["ends"])
    if not upper or upper != {'start' if x=='end' else 'end' for x in lower}:
        raise ValueError(f"The two long sides did not confirm the same flap end ({upper}, {lower}).")
    default_inset_mm = .30 if white_backing else .38
    coverages = []
    for side, fitted in enumerate(fits):
        name = SIDES[side]
        info = diagnostics['edges'][name]
        inset_mm = default_inset_mm
        if side == 2 and protect_bottom_print and glyphs_near_cut(aligned, fitted, pad, ppm, inset_mm*ppm):
            # Recover space for the glyphs while staying inside the optical
            # transition between the print and its backing.
            inset_mm = .28
            info['bottom_print_protected'] = True
        fit = inset_profile(len(fitted), info, inset_mm*ppm, pad=pad)
        if info['ends']:
            points = edges[name]
            colour_measurements = None
            if not white_backing:
                try:
                    x_colour,y_colour,_ = measure(side, predicted=fitted, chromatic=True)
                    colour_measurements = (x_colour,y_colour)
                except ValueError:
                    pass
            fit = rounded_cut(fit,len(fitted),info,(np.array(points['x']),np.array(points['y'])),ppm,pad,
                              colour_measurements, inset_mm=inset_mm)
            if inset_mm == default_inset_mm and not white_backing and any('rounding_half_width_mm' not in end for end in info['ends'].values()):
                candidate = colour_rounding(measure, side, fitted, info, ppm, pad, near_corner=near_corner)
                if candidate is not None:
                    fit, diagnostics['edges'][name], edges[name] = candidate
                    diagnostics['edges'][name]['measurement'] = 'backing chroma confirmed rounded notch'
        if side in (1,3) and not white_backing:
            inset = print_preserving_cut(aligned,side,fitted,pad,ppm)
            if inset is not None:
                fit = inset_profile(len(fitted),info,0,pad=pad)+inset
                info['print_inset_mm'] = [float(inset[pad]/ppm),float(inset[len(inset)-pad-1]/ppm)]
        if side in (1,3) and not white_backing:
            corrected = remaining_shadow_cut(aligned, covered, side, fit, pad, ppm)
            if corrected is not None:
                fit, info['shadow_correction'] = corrected
            corrected = unprinted_rim_cut(aligned, covered, side, fit, pad, ppm)
            if corrected is not None:
                fit, info['unprinted_rim_correction'] = corrected
        preserve = protect_bottom_print and (side in (1, 3) or info.get('bottom_print_protected', False))
        if not white_backing and (side == 2 or preserve):
            corrected = refine_cut_to_paper(aligned, covered, side, fit, info, pad, ppm, protect_print=preserve)
            if corrected is not None:
                fit, info['paper_face_correction'] = corrected
        yy = np.arange((h if side in (0,2) else w)+2*pad)[:, None] - pad
        q = yy - fit
        coverage = np.uint8(np.round(255*np.clip(q+.5,0,1)))
        coverages.append(np.rot90(coverage, -side))
    alpha = np.minimum.reduce(coverages)
    y,x = np.nonzero(alpha)
    if not x.size:
        raise ValueError("No paper remained after applying the fitted outline.")
    left,right,top,bottom = int(x.min()),int(x.max()+1),int(y.min()),int(y.max()+1)
    pixels = aligned[top:bottom, left:right]
    return np.dstack((pixels, alpha[top:bottom, left:right])), diagnostics
