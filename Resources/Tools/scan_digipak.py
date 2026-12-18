"""Measure single digipak panels against coloured scanner backing."""
import cv2
import numpy as np


PACKAGING = ('digipak', 'digisleeve')


def panel_size(long, short, part):
    # A front scan can include the spine and its hinge. The panel itself is
    # the same height as the back.
    return 136 <= long <= (156 if part == 'front' else 147) and 121 <= short <= 131


def spined_panel_size(long, short):
    return 132 <= long <= 180 and 119 <= short <= 132


def _edge(image, start, stop, guess, ppm):
    reach = round(9 * ppm)
    pad = round(3 * ppm)
    lo, hi = max(2, guess - reach), min(image.shape[1] - 2, guess + reach)
    if lo >= hi or stop - start < 8 * pad or start < pad or stop + pad >= image.shape[0]:
        return None
    rows = np.arange(start + pad, stop - pad)
    gradient = np.linalg.norm(image[:, lo + 2:hi + 2] - image[:, lo - 2:hi - 2], axis=2)
    outside = np.r_[gradient[start - pad:start], gradient[stop:stop + pad]]
    penalty = np.minimum(outside, 30).mean(axis=0)
    score = np.minimum(gradient[rows], 30).mean(axis=0) - penalty
    peak = int(np.argmax(score))
    if score[peak] < 9:
        return None

    # Refine the scanner tilt from local measurements on that same edge.
    radius = round(1.7 * ppm)
    first, last = max(0, peak - radius), min(hi - lo, peak + radius + 1)
    blocks = np.array_split(rows, 24)
    positions = np.array([block.mean() for block in blocks])
    profiles = np.array([np.minimum(gradient[block, first:last], 30).mean(axis=0) for block in blocks])
    indices = profiles.argmax(axis=1)
    strong = profiles.max(axis=1) >= 12
    if strong.sum() < 19:
        return None
    samples = np.float32(np.column_stack((positions[strong], lo + first + indices[strong])))
    vx, vy, x, y = cv2.fitLine(samples, cv2.DIST_HUBER, 0, .01, .01).ravel()
    slope = float(vy / vx)
    intercept = float(y - slope*x)
    if abs(slope) > .015 or np.count_nonzero(abs(samples[:, 1] - (slope*samples[:, 0] + intercept)) <= .55*ppm) < 18:
        return None
    return slope, intercept


def panel_corners(image, ppm):
    """Return a corroborated four-edge outline at the caller's scale."""
    if ppm <= 0 or min(image.shape[:2])/ppm < 132:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    for near, far in ((.05, .14), (.01, .04)):
        # A compact archive scan may have paper under the normal backing
        # sample. Try the narrower margins only if the usual fit fails.
        corners = _panel_on_backing(lab, ppm, near, far)
        if corners is not None:
            return corners
    return None


def _panel_on_backing(lab, ppm, near, far):
    seed = _panel_seed(lab, ppm, near, far, 166)
    if seed is None:
        return None
    corners = _fit_panel(lab, ppm, seed)
    if corners is None:
        return None
    if near < .05:
        # Every side still needs scanner backing and its measured transition.
        height, width = lab.shape[:2]
        clearance = np.minimum(corners, [width-1, height-1]-corners)
        if clearance.min() < .55*ppm:
            return None
    return corners if panel_size(*dimensions(corners, ppm), 'front') else None


def _panel_seed(lab, ppm, near, far, max_width):
    height, width = lab.shape[:2]
    left = np.median(lab[:, round(width*near):round(width*far)], axis=1)
    right = np.median(lab[:, round(width*(1-far)):round(width*(1-near))], axis=1)
    edge_colour = np.concatenate((left, right))[:, 1:] - 128
    if np.median(np.linalg.norm(edge_colour, axis=1)) < 9:
        return None
    distance = np.minimum(np.linalg.norm(lab - left[:, None], axis=2),
                          np.linalg.norm(lab - right[:, None], axis=2))
    mask = np.uint8(distance > 14)
    for operation, mm in ((cv2.MORPH_OPEN, 4), (cv2.MORPH_CLOSE, 6)):
        mask = cv2.morphologyEx(mask, operation, np.ones((round(mm*ppm),)*2, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for outline in contours:
        (x, y), (w, h), angle = cv2.minAreaRect(outline)
        long, short = sorted((w/ppm, h/ppm), reverse=True)
        if 132 <= long <= max_width and 116 <= short <= 139 and cv2.contourArea(outline) >= .84*w*h:
            candidates.append((x, y, w, h, angle))
    if len(candidates) != 1:
        return None
    return candidates[0]


def _fit_panel(image, ppm, seed, *, tight=False):
    height, width = image.shape[:2]
    x, y, w, h, angle = seed
    if abs(angle) > 45:
        angle -= np.copysign(90, angle)
        w, h = h, w
    transform = cv2.getRotationMatrix2D((x, y), angle, 1)
    measured = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE
                              if tight else cv2.BORDER_CONSTANT)
    left_x, right_x = round(x-w/2), round(x+w/2)
    top_y, bottom_y = round(y-h/2), round(y+h/2)
    cross = measured.transpose(1, 0, 2)
    if tight:
        vertical = [_backing_contact(measured, top_y, bottom_y, edge, ppm, inward)
                    for edge, inward in ((left_x, 1), (right_x, -1))]
        horizontal = [_backing_contact(cross, left_x, right_x, edge, ppm, inward)
                      for edge, inward in ((top_y, 1), (bottom_y, -1))]
    else:
        vertical = [_edge(measured, top_y, bottom_y, edge, ppm) for edge in (left_x, right_x)]
        horizontal = [_edge(cross, left_x, right_x, edge, ppm) for edge in (top_y, bottom_y)]
    if None in vertical or None in horizontal:
        return None
    corners = []
    for v, h in ((0, 0), (1, 0), (1, 1), (0, 1)):
        vs, vi = vertical[v]
        hs, hi = horizontal[h]
        # Subpixel rasterisation safety, far smaller than the normal paper trim.
        inset = .13*ppm
        vi += inset if v == 0 else -inset
        hi += inset if h == 0 else -inset
        corners.append(np.linalg.solve([[1, -vs], [-hs, 1]], [vi, hi]))
    return cv2.transform(np.float32([corners]), cv2.invertAffineTransform(transform))[0]


def _backing_contact(image, start, stop, guess, ppm, inward):
    """Measure contact with the backing, even if it is only a few pixels wide."""
    reach = round(4.5*ppm)
    lo, hi = max(0, guess-reach), min(image.shape[1], guess+reach)
    margin = round(4*ppm)
    first, last = start + margin, stop - margin
    if last - first < 24 or hi - lo < reach or start < 0 or stop >= image.shape[0]:
        return None
    # The scanner backing beside the ends of the edge also supplies its
    # colour when the backing at the frame is partly covered by paper.
    pad = round(2*ppm)
    x0, x1 = max(0, guess-pad), min(image.shape[1], guess+pad)
    beyond_corners = np.concatenate((image[max(0, start-pad):start, x0:x1],
                                     image[stop:stop+pad, x0:x1]))
    if not beyond_corners.size:
        return None
    outer = image[first:last, :round(.8*ppm)] if inward > 0 else image[first:last, -round(.8*ppm):]
    weight = np.float32([.62, 1, 1])
    corner_colour = np.median(beyond_corners, axis=(0, 1))*weight
    if np.linalg.norm(corner_colour[1:] - 128) < 9:
        return None
    reference = np.array([np.median(block, axis=(0, 1)) for block in np.array_split(outer, 24)])*weight
    reference[np.linalg.norm(reference[:, 1:] - corner_colour[1:], axis=1) >= 8] = corner_colour
    profiles = np.array([np.median(block, axis=0)
                         for block in np.array_split(image[first:last, lo:hi], 24)])*weight
    if inward < 0:
        profiles = profiles[:, ::-1]
    step = max(1, round(.13*ppm))
    stay = max(4, round(.26*ppm))
    indices = np.arange(1, profiles.shape[1]-stay-step-1)
    before = profiles[:, np.maximum(0, indices-step)]
    after = profiles[:, indices+step]
    change = np.linalg.norm(after - before, axis=2)
    outside = np.linalg.norm(before - reference[:, None], axis=2)
    inside = np.minimum(np.linalg.norm(after - reference[:, None], axis=2),
                        np.linalg.norm(profiles[:, indices+step+stay] - reference[:, None], axis=2))
    possible = (outside <= 21) & (change >= 7) & (inside >= 14) & (inside-outside >= 6)
    positions = [block.mean() for block in np.array_split(np.arange(first, last), 24)]
    samples = []
    for pos, transitions, strength in zip(positions, possible, change):
        hits = np.flatnonzero(transitions)
        if not hits.size:
            continue
        # On thicker stock the backing darkens first. Localise the contact
        # near that first transition, away from lines further into the print.
        i = hits[0]
        local = strength[i:i+round(1.15*ppm)]
        contact = indices[i + int(np.argmax(local))]
        samples.append((pos, lo+contact if inward > 0 else hi-1-contact))
    if len(samples) < 19:
        return None
    samples = np.float32(samples)
    vx, vy, x, y = cv2.fitLine(samples, cv2.DIST_HUBER, 0, .01, .01).ravel()
    slope = float(vy/vx)
    intercept = float(y-slope*x)
    close = abs(samples[:, 1] - (slope*samples[:, 0] + intercept)) <= .28*ppm
    if abs(slope) > .015 or close.sum() < 18:
        return None
    return slope, intercept


def dimensions(corners, ppm):
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return sorted((float(sides[0]+sides[2])/(2*ppm), float(sides[1]+sides[3])/(2*ppm)), reverse=True)


def _exclude_backing(source, corners, ppm, *, spined=False):
    """Refine only when the backing colour still crosses a measured cut."""
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    w, h = round((sides[0]+sides[2])/2), round((sides[1]+sides[3])/2)
    pad = round(2 * ppm)
    target = np.float32([[pad, pad], [pad+w-1, pad], [pad+w-1, pad+h-1], [pad, pad+h-1]])
    transform = cv2.getPerspectiveTransform(corners, target)
    rgb = np.asarray(source.convert('RGB'))
    view = cv2.warpPerspective(rgb, transform, (w+2*pad, h+2*pad))
    lab = cv2.cvtColor(view, cv2.COLOR_RGB2LAB).astype(np.float32)
    offsets = []
    for side in range(4):
        rotated = np.rot90(lab, side)
        margin = rotated.shape[1]//10
        edge = rotated[:2*pad+1, margin:-margin, 1:]
        reference = np.median(edge[:pad//2], axis=0)
        distance = np.linalg.norm(edge - reference, axis=2)
        backed = (distance < 9).mean(axis=1)
        stable = max(2, round(.35*ppm))
        transitions = [step for step in range(1, pad-stable)
                       if np.all(backed[pad+step:pad+step+stable] < .16)]
        # Keep the original line if a thin remnant is only visible at a
        # corner, or the backing does not have a coherent transition.
        move = transitions[0] if backed[pad] > .45 and transitions else 0
        if move:
            move += _shadow_depth(rotated[:, margin:-margin], pad+move, ppm)
        if spined and not move:
            move = _cast_shadow_contact(rotated[:, margin:-margin], pad, ppm)
        offsets.append(move)
    top, right, bottom, left = offsets
    target += np.float32([[left, top], [-right, top], [-right, -bottom], [left, -bottom]])
    return cv2.perspectiveTransform(target[None], np.linalg.inv(transform))[0]


def _cast_shadow_contact(strip, cut, ppm):
    """A fold lifted off the glass can cast a dark but smooth band."""
    light = strip[:, :, 0]
    step = max(3, round(.21*ppm))
    limit = min(round(1.7*ppm), light.shape[0] - cut - 3*step)
    sample = light[cut-6*step:cut+limit+3*step]
    if cut < 6*step or limit < 3*step:
        return 0
    blocks = np.array_split(sample, 12, axis=1)
    levels = np.stack([np.median(block, axis=1) for block in blocks])
    grain = np.stack([np.mean(abs(block[:, 2:] - block[:, :-2]) > 7, axis=1)
                      for block in blocks])
    edge = 6*step
    lit = levels[:, :step].mean(axis=1)
    dark = levels[:, edge-step:edge+step].mean(axis=1)
    shadow = (lit-dark > 55) & (dark < 60) & (grain[:, edge-step:edge+step].mean(axis=1) < .02)
    if shadow.sum() < 9:
        return 0
    positions = []
    textured = 0
    offsets = np.arange(2*step, limit+1)
    for level, texture in zip(levels[shadow], grain[shadow]):
        rows = edge+offsets
        contrast = level[rows+step] - level[rows-step]
        i = int(np.argmax(contrast))
        y = rows[i]
        if contrast[i] >= 38 and texture[y-step:y].mean() < .045:
            positions.append(offsets[i])
            textured += texture[y+step:y+3*step].mean() > .045
    if len(positions) < 9 or textured < 7 or np.ptp(np.quantile(positions, [.1, .9])) > .30*ppm:
        return 0
    # Use the measured contact, with the same small safety inset as the
    # perimeter fit. The grain test locates print past the bright rim.
    return round(np.quantile(positions, .8)) + max(1, round(.13*ppm))


def _shadow_depth(strip, cut, ppm):
    """The backing can darken before the actual contact line of a thick panel."""
    step = max(2, round(.18*ppm))
    limit = min(round(1.6*ppm), strip.shape[0] - cut - 2*step)
    lightness = strip[:, :, 0]
    if np.median(lightness[cut-step:cut]) - np.median(lightness[cut+step:cut+2*step]) < 22:
        return 0
    bands = np.array_split(lightness, 8, axis=1)
    profiles = np.stack([np.median(band, axis=1) for band in bands])
    for offset in range(2*step, limit):
        y = cut + offset
        before = profiles[:, y-step:y].mean(axis=1)
        after = profiles[:, y:y+step].mean(axis=1)
        grain = np.abs(lightness[y:y+step, 2:] - lightness[y:y+step, :-2])
        shadow = np.abs(lightness[y-step:y, 2:] - lightness[y-step:y, :-2])
        if (np.count_nonzero((before < 48) & (after - before > 35)) >= 6
                and (grain > 7).mean() > .35 and (shadow > 7).mean() < .18):
            return offset
    return 0


def _source_outline(source, dpi):
    from PIL import Image

    ppm = dpi/25.4
    scale = min(1., 6/ppm)
    size = tuple(round(n*scale) for n in source.size)
    preview = cv2.cvtColor(np.asarray(source.convert('RGB').resize(size, Image.Resampling.BOX)), cv2.COLOR_RGB2BGR)
    corners = panel_corners(preview, ppm*scale)
    if corners is not None:
        corners /= np.float32(np.array(size) / source.size)
        return _exclude_backing(source, corners, ppm)

    lab = cv2.cvtColor(preview, cv2.COLOR_BGR2LAB).astype(np.float32)
    for near, far in ((.05, .14), (.01, .04)):
        seed = _panel_seed(lab, ppm*scale, near, far, 183)
        if seed is None:
            continue
        corners = _fit_panel(lab, ppm*scale, seed)
        if corners is not None and spined_panel_size(*dimensions(corners, ppm*scale)):
            clearance = np.minimum(corners, np.array(size)-1-corners)
            if clearance.min() >= .55*ppm*scale:
                corners /= np.float32(np.array(size) / source.size)
                return _exclude_backing(source, corners, ppm, spined=True)

    # The low-resolution preview can entirely lose a sliver of backing.
    # Only use a native-resolution fit for a panel already located near the
    # scan frame by the preview.
    seed = _panel_seed(lab, ppm*scale, .01, .04, 183)
    if seed is None:
        return None
    x, y, w, h, angle = seed
    if abs(angle) > 45:
        w, h = h, w
    if min(x-w/2, y-h/2, size[0]-x-w/2, size[1]-y-h/2) > 1.5*ppm*scale:
        return None
    native = cv2.cvtColor(np.asarray(source.convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)
    seed = (*(value/scale for value in seed[:4]), seed[4])
    corners = _fit_panel(native, ppm, seed, tight=True)
    if (corners is not None and np.minimum(corners, np.array(source.size)-1-corners).min() >= 0
            and spined_panel_size(*dimensions(corners, ppm))):
        return corners
    return None


def measure(path, dpi):
    from PIL import Image

    with Image.open(path) as source:
        corners = _source_outline(source, dpi)
    return dimensions(corners, dpi/25.4) if corners is not None else None


def _without_exposed_stock(image, ppm):
    """A pale, smooth core beside the back print is stock seen edge-on."""
    candidates = []
    step = max(2, round(.18*ppm))
    for side in range(4):
        turned = np.rot90(image, side)
        margin = turned.shape[1]//30
        edge = turned[:round(1.2*ppm), margin:-margin]
        if edge.shape[2] == 4 and np.any(edge[:, :, 3] < 255):
            continue
        band = cv2.cvtColor(edge[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        outer = band[:step]
        if (np.mean(outer[:, :, 0] > 232) < .88
                or np.mean(np.linalg.norm(outer[:, :, 1:]-128, axis=2) < 14) < .88):
            continue
        grain = np.abs(band[:, 2:] - band[:, :-2]).mean(axis=2)
        groups = np.array_split(grain, 16, axis=1)
        profiles = np.stack([(group > 3).mean(axis=1) for group in groups], axis=1)
        if np.count_nonzero(profiles[:step].mean(axis=0) < .10) < 14:
            continue
        stable = np.lib.stride_tricks.sliding_window_view(profiles > .35, step, axis=0).sum(axis=2) >= step-1
        found = stable.any(axis=0)
        if found.sum() < 13:
            continue
        positions = stable.argmax(axis=0)[found]
        inset = float(np.quantile(positions, .9)) + .07*ppm
        if not (.22*ppm <= np.median(positions) and inset <= .90*ppm):
            continue

        # Locate the end of the bare stock in smaller bands. The transition
        # can approach the outside of the scan at one end of the panel.
        light = np.stack([np.median(block[:, :, 0], axis=1)
                          for block in np.array_split(band, 32, axis=1)])
        baseline = np.median(light[:, 1:step+1], axis=1)
        dark = light < baseline[:, None] - 16
        sustained = np.lib.stride_tricks.sliding_window_view(dark, step, axis=1).all(axis=2)
        depth = sustained[:, step:].argmax(axis=1) + step
        valid = sustained[:, step:].any(axis=1) & (baseline >= 240) & (depth <= 1.15*ppm)
        if valid.sum() < 27 or not (valid[:3].any() and valid[-3:].any()):
            continue
        centers = margin + (np.arange(32) + .5)*(turned.shape[1] - 2*margin)/32
        # A shallow taper is one straight edge. Local changes in print or
        # tiny bends must not steer the cut in and out along the panel.
        measured = depth[valid] + .09*ppm
        x = centers[valid]
        slope, intercept = np.polyfit(x, measured, 1)
        error = measured - (slope*x + intercept)
        if np.quantile(abs(error), .90) > .20*ppm:
            continue
        allowance = np.clip(np.quantile(error, .8), 0, .10*ppm)
        profile = slope*np.arange(turned.shape[1]) + intercept + allowance
        if profile.min() < 0 or profile.max() > 1.25*ppm:
            continue
        candidates.append((side, profile))
    if len(candidates) != 1:
        return image
    side, profile = candidates[0]
    turned = np.rot90(image, side)
    first = int(np.floor(profile.min()))
    cut = turned[first:].copy() if turned.shape[2] == 4 else cv2.cvtColor(turned[first:], cv2.COLOR_BGR2BGRA)
    rows = np.arange(first, int(np.ceil(profile.max())) + 1)
    coverage = np.rint(255*np.clip(rows[:, None] + .5 - profile, 0, 1)).astype(np.uint8)
    np.minimum(cut[:len(rows), :, 3], coverage, out=cut[:len(rows), :, 3])
    return np.rot90(cut, -side).copy()


def _straight_pale_contact(lab, cut, ppm):
    """Find one straight cut inside a narrow blank paper margin."""
    px = lambda mm: max(1, round(mm*ppm))
    count = lab.shape[1]
    step = px(.26)
    half = px(.20)
    probes = np.arange(0, count, step)
    profiles = np.stack([np.median(lab[:, max(0, pos-half):pos+half+1], axis=1)
                         for pos in probes], axis=1)
    outside = np.median(profiles[cut-px(1.55):cut-px(.95)], axis=0)
    inside = np.median(profiles[cut+px(.42):cut+px(.95)], axis=0)
    lift = inside[:, 0]-outside[:, 0]
    colour = inside[:, 2]-outside[:, 2]
    reliable = (outside[:, 2] <= 121) & (inside[:, 0] >= 205) & (lift >= 38) & (colour >= 9)
    depths = np.arange(-px(.40), px(.46)+1)
    progress = np.minimum((profiles[:, :, 0]-outside[:, 0])/np.maximum(1., lift),
                          (profiles[:, :, 2]-outside[:, 2])/np.maximum(1., colour))
    threshold = .52
    reached = (progress[cut+depths[:, None]+np.arange(px(.13))] >= threshold).all(axis=1)
    contact = depths[reached.argmax(axis=0)]
    reliable &= reached.any(axis=0)
    need = reliable & (contact >= px(.095))
    active = need & (np.r_[False, need[:-1]] | np.r_[need[1:], False])
    if reliable.mean() < .95 or active.sum() < 4:
        return None

    columns = np.arange(len(probes))
    before = progress[cut+contact-1, columns]
    after = progress[cut+contact, columns]
    fraction = np.clip((threshold-before)/np.maximum(after-before, .001), 0, 1)
    measured = contact-1+fraction
    inset = float(np.quantile(measured[active], .90)+.04*ppm)
    if inset > .36*ppm:
        return None
    # The straight line may extend past a local bend in blank stock. Check
    # the full width before discarding it, including small dark strokes.
    bottom = cut+int(np.ceil(inset))
    if np.min(np.median(profiles[bottom+px(.25):bottom+px(.65), :, 0], axis=0)) < 194:
        return None
    strip = lab[cut:bottom]
    ink = (strip[:, :, 0] < 141) & (strip[:, :, 2] > 121)
    _, _, components, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    if np.any(components[1:, cv2.CC_STAT_AREA] >= max(3, px(.07)**2)):
        return None
    return np.full(count, inset)


def _perimeter_contact(lab, cut, ppm, *, spined=False):
    """Recheck a fitted panel edge against the native pixels on both sides."""
    px = lambda mm: max(1, round(mm*ppm))
    margin = max(1, round(.045*lab.shape[1]))
    blocks = np.array_split(lab[:, margin:-margin], 24, axis=1)
    if min(block.shape[1] for block in blocks) < 8:
        return None
    profile = np.stack([np.median(block, axis=1) for block in blocks], axis=1)
    grain = np.stack([np.mean(np.abs(block[:, 2:, 0]-block[:, :-2, 0]) > 7, axis=1)
                      for block in blocks], axis=1)
    luminance = profile[:, :, 0]
    outside = np.median(profile[cut-px(1.55):cut-px(.95)], axis=0)
    inside = np.median(profile[cut+px(.42):cut+px(.95)], axis=0)
    smooth_outside = np.median(grain[cut-px(1.35):cut-px(.9)], axis=0) < .055
    b = profile[:, :, 2]
    positions = np.arange(cut-px(.44), cut+px(.77)+1)
    neighbours = np.arange(px(.16))
    measurements = np.full(len(blocks), np.nan)

    # A yellow backing can still colour the shadow where the print is
    # already dark. Read its passage to neutral ink along the straight edge.
    dark_print = np.median(profile[cut+px(.93):cut+px(1.38)], axis=0)
    warm = (smooth_outside & (outside[:, 2] >= 146)
            & (dark_print[:, 0] <= 65) & (dark_print[:, 2] <= 135))
    if warm.sum() >= 17:
        limit = np.maximum(dark_print[:, 2]+5, 134)
        recovery = (b[positions[:, None]+neighbours] <= limit).all(axis=1)
        for i in np.flatnonzero(warm & recovery.any(axis=0)):
            depth = positions[np.argmax(recovery[:, i])] - cut
            if depth <= px(.60):
                measurements[i] = depth

    # A thick fold can cast a dark strip. Both an exterior fade and the
    # subsequent onset of printed texture must be present in the same blocks.
    dark_start, dark_end = cut+px(.05), cut+px(.34)
    dark = np.min(luminance[dark_start:dark_end], axis=0)
    dark_fade = (smooth_outside & (outside[:, 2] <= 122) & (outside[:, 0]-dark >= 75)
                 & (dark < 42) & (np.mean(grain[dark_start:cut+px(.26)], axis=0) < .045)
                 & (np.median(grain[cut+px(.79):cut+px(1.34)], axis=0) > .115))
    if dark_fade.sum() >= 17:
        for i in np.flatnonzero(dark_fade):
            low = dark[i]
            row = luminance[:, i]
            activity = grain[:, i]
            start = cut+px(.22)
            for hit in range(start, cut+px(.72)+1):
                if (row[hit] >= low+10 and row[hit] - row[hit-px(.10)] >= 7
                        and np.mean(activity[hit:hit+px(.73)]) > .095):
                    measurements[i] = hit-cut
                    break

    # A confirmed backing sliver near a folded corner may need slightly
    # more clearance. The digipak still has a single straight paper edge.
    if spined and not np.isfinite(measurements).any():
        pale = (smooth_outside & (outside[:, 2] <= 120)
                & (inside[:, 0] >= 217) & (inside[:, 2] >= outside[:, 2]+11))
        if pale.sum() >= 18:
            target_l = outside[:, 0]+.76*(inside[:, 0]-outside[:, 0])
            target_b = outside[:, 2]+.74*(inside[:, 2]-outside[:, 2])
            recovery = ((luminance[positions[:, None]+neighbours] >= target_l)
                        & (b[positions[:, None]+neighbours] >= target_b)).all(axis=1)
            depth = positions[np.argmax(recovery, axis=0)] - cut
            visible = pale & recovery.any(axis=0) & (depth >= px(.15)) & (depth <= px(.32))
            confirmed = visible & (np.r_[False, visible[:-1]] | np.r_[visible[1:], False])
            if confirmed.any():
                return _straight_pale_contact(lab, cut, ppm)

    supported = np.isfinite(measurements)
    if supported.sum() < 17 or min(s.sum() for s in np.array_split(supported, 3)) < 4:
        return None
    x = margin+(np.arange(len(blocks))+.5)*(lab.shape[1]-2*margin)/len(blocks)
    slope, intercept = np.polyfit(x[supported], measurements[supported], 1)
    error = measurements[supported] - (slope*x[supported]+intercept)
    if np.quantile(abs(error), .90) > .16*ppm or abs(slope) > .006:
        return None
    end = slope*np.array([0, lab.shape[1]-1])+intercept
    if end.max() < .13*ppm or end.min() < -.44*ppm or end.max() > .70*ppm:
        return None
    allowance = np.clip(np.quantile(error, .75), 0, .09*ppm)+.055*ppm
    return slope*np.arange(lab.shape[1])+intercept+allowance


def _narrow_backing_contact(lab, cut, ppm):
    """Follow backing colour still mixed into a measured folded-paper edge."""
    px = lambda mm: max(1, round(mm*ppm))
    span = lab.shape[1]
    margin = round(.032*span)
    blocks = np.array_split(lab[:, margin:-margin], 36, axis=1)
    profiles = np.stack([np.median(block, axis=1) for block in blocks], axis=1)
    grain = np.stack([np.mean(abs(block[:, 2:, 0]-block[:, :-2, 0])>7, axis=1)
                      for block in blocks], axis=1)
    outside = np.median(profiles[cut-px(1.6):cut-px(1.05)], axis=0)
    inside = np.median(profiles[cut+px(.60):cut+px(1.35)], axis=0)
    delta = inside[:, 2]-outside[:, 2]
    separation = abs(delta)
    signal = np.sign(delta)*(profiles[:, :, 2]-outside[:, 2])
    backing = (((outside[:, 2] <= 120) | (outside[:, 2] >= 146)) & (separation >= 9)
               & (grain[cut-px(1.6):cut-px(1.05)].mean(axis=0) < .085))
    depths = np.arange(-px(.25), px(.43)+1)
    offsets = cut+depths[:, None]+np.arange(px(.16))
    recovery = (signal[offsets] >= .76*separation).all(axis=1)
    contact = depths[recovery.argmax(axis=0)]
    visible = backing & recovery.any(axis=0) & (contact >= px(.08)) & (contact <= px(.38))
    visible &= signal[cut] <= .66*separation
    continuous = visible & (np.r_[False, visible[:-1]] | np.r_[visible[1:], False])
    if not continuous.any():
        return None
    x = margin+(np.arange(len(blocks))+.5)*(span-2*margin)/len(blocks)
    # A well measured straight contact can bridge a scuffed stretch where
    # the backing estimate itself is intermittent.
    if backing.sum() >= 32 and continuous.sum() >= 26:
        fit = np.polyfit(x[continuous], contact[continuous], 1)
        error = contact[continuous]-np.polyval(fit, x[continuous])
        if np.quantile(abs(error), .90) <= .16*ppm:
            line = np.polyval(fit, np.arange(span)) + min(0, np.quantile(error, .20))
            if line.min() >= 1 and line.max() <= .39*ppm:
                return line
    return None


def _raised_paper_contact(lab, cut, ppm):
    """Locate the print beyond a smooth lifted edge casting a shaded strip."""
    px = lambda mm: max(1, round(mm*ppm))
    span = lab.shape[1]
    margin = round(.04*span)
    blocks = np.array_split(lab[:, margin:-margin], 28, axis=1)
    profiles = np.stack([np.median(block, axis=1) for block in blocks], axis=1)
    grain = np.stack([np.mean(abs(block[:, 2:, 0]-block[:, :-2, 0])>7, axis=1)
                      for block in blocks], axis=1)
    outside = np.median(profiles[cut-px(1.55):cut-px(1.0)], axis=0)
    backing = np.median(profiles[:px(.40)], axis=0)
    inside = np.median(profiles[cut+px(1.02):cut+px(1.46)], axis=0)
    at_cut = np.median(profiles[cut:cut+px(.21)], axis=0)
    lift = inside[:, 0]-at_cut[:, 0]
    pale = ((backing[:, 2] <= 121) & (inside[:, 2]-backing[:, 2] >= 8)
            & (outside[:, 0] < 75) & (inside[:, 0] >= 191)
            & (at_cut[:, 0]-outside[:, 0] > 36) & (lift > 43)
            & (grain[cut:cut+px(.36)].mean(axis=0) < .12)
            & (grain[cut+px(.75):cut+px(1.20)].mean(axis=0) > .027))
    depths = np.arange(px(.13), px(1.13))
    reached = (profiles[cut+depths[:, None]+np.arange(px(.13)), :, 0]
               >= at_cut[:, 0]+.78*lift).all(axis=1)
    contact = depths[reached.argmax(axis=0)]
    valid = pale & reached.any(axis=0) & (contact >= px(.25)) & (contact <= px(1.05))
    # A shadow that is visible against pale print alone does not establish a
    # new edge. In particular, it must not make a straight edge dip at the
    # transition to dark artwork.
    if valid.sum() < 22 or min(group.sum() for group in np.array_split(valid, 3)) < 6:
        return None
    x = margin+(np.arange(len(blocks))+.5)*(span-2*margin)/len(blocks)
    fit = np.polyfit(x[valid], contact[valid], 1)
    error = contact[valid]-np.polyval(fit, x[valid])
    if np.quantile(abs(error), .90) > .16*ppm:
        return None
    return np.maximum(0, np.polyval(fit, np.arange(span)) + min(0, np.quantile(error, .20)))


def _refine_panel_perimeter(image, transform, size, ppm, *, spined, inside=False, edge_notes=None):
    """Apply a straight subpixel mask without warping retained print again."""
    w, h = size
    pad = round(2*ppm)
    strips = (
        (w, [[1, 0, 0], [0, 1, pad], [0, 0, 1]]),
        (h, [[0, 1, 0], [-1, 0, w-1+pad], [0, 0, 1]]),
        (w, [[-1, 0, w-1], [0, -1, h-1+pad], [0, 0, 1]]),
        (h, [[0, -1, h-1], [1, 0, pad], [0, 0, 1]]),
    )
    contacts = []
    for side, (span, turn) in enumerate(strips):
        strip = cv2.warpPerspective(image, np.float64(turn) @ transform, (span, 2*pad+1))
        lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
        line = _perimeter_contact(lab, pad, ppm, spined=spined)
        measured = []
        if line is None and (spined or inside):
            measured.append(_narrow_backing_contact(lab, pad, ppm))
        if spined:
            measured.append(_raised_paper_contact(lab, pad, ppm))
        for contact in measured:
            if contact is not None:
                line = contact if line is None else np.maximum(line, contact)
        if line is not None:
            contacts.append((side, line))
            if edge_notes is not None:
                edge_notes.append({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                   'max_inset_px': round(float(line.max()), 2)})
    cut = cv2.warpPerspective(image, transform, (w, h))
    return _apply_perimeter_mask(cut, contacts)


def _interior_flap(image, ppm):
    """Find a narrow pale hinge attached to a separate dark printed panel."""
    px = lambda mm: max(1, round(mm*ppm))
    for side in range(4):
        view = np.rot90(image, side)
        if view.shape[0] < px(112) or view.shape[1] < px(115):
            continue
        # A true flap ends along a whole side. Printed lines and shadows in
        # the panel may be strong, but usually lack a separate pale field.
        border = round(.04*view.shape[1])
        strip = np.ascontiguousarray(view[:px(23), border:-border, :3])
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        bright = np.stack([(section > 168).mean(axis=1) for section in np.array_split(gray, 18, axis=1)], axis=1)
        near = np.median(bright[px(.65):px(1.40)], axis=0)
        if (near >= .69).sum() < 15:
            continue
        depth = np.arange(px(1.7), min(px(19), len(bright)-px(2.5)))
        before = np.stack([bright[i-px(.55):i-px(.18)].mean(axis=0) for i in depth])
        after = np.stack([bright[i+px(.28):i+px(1.24)].mean(axis=0) for i in depth])
        transition = before-after
        hits = (before > .63) & (after < .44) & (transition > .44) & (near >= .69)
        best = np.where(hits, transition, -1).argmax(axis=0)
        valid = hits[best, np.arange(len(near))]
        if valid.sum() < 15 or min(group.sum() for group in np.array_split(valid, 3)) < 4:
            continue
        depth = depth[best[valid]]
        if np.ptp(np.quantile(depth, [.1, .9])) > .42*ppm:
            continue
        row = round(np.quantile(depth, .7))
        if view.shape[0]-row >= px(114):
            return side, row
    return None


def _duplicate_spine(back, front, ppm, front_ppm):
    """Locate a shared spine on the wider back scan from its print and fold."""
    if max(back.shape[:2])/ppm < max(front.shape[:2])/front_ppm+3:
        return None

    def bands(image, scale):
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        for side in range(4):
            view = np.rot90(gray, side)
            strip = view[:round(26*scale)]
            yield cv2.resize(strip, None, fx=8/scale, fy=8/scale, interpolation=cv2.INTER_AREA)

    other = list(bands(front, front_ppm))
    confirmed = []
    for side, back_band in enumerate(bands(back, ppm)):
        middle = back_band[:, round(.05*back_band.shape[1]):round(.95*back_band.shape[1])]
        profiles = np.stack([np.median(section, axis=1) for section in np.array_split(middle, 24, axis=1)], axis=1)
        gradient = np.abs(profiles[2:]-profiles[:-2])
        first, stop = 5*8, 21*8
        depth = first+np.argmax(np.median(gradient[first:stop], axis=1))
        if np.count_nonzero(gradient[depth] >= 7) < 20:
            continue
        for front_band in other:
            span = front_band.shape[1]
            if abs(back_band.shape[1]-span) > .035*span:
                continue
            for mirror in (False, True):
                matched = back_band[:, ::-1] if mirror else back_band
                matched = cv2.resize(matched, (span, matched.shape[0]), interpolation=cv2.INTER_AREA)
                comparisons = []
                margin = round(.020*span)
                for start, end in ((.05, .34), (.65, .97)):
                    x0, x1 = round(start*span), round(end*span)
                    model = np.maximum(160.-front_band[24:84, x0:x1], 0).astype(np.float32)
                    window = np.maximum(160.-matched[12:114, x0-margin:x1+margin], 0).astype(np.float32)
                    if model.std() < 15:
                        break
                    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(window, model, cv2.TM_CCOEFF_NORMED))
                    comparisons.append((score, x, y))
                if len(comparisons) != 2:
                    continue
                (a, x0, y0), (b, x1, y1) = comparisons
                if min(a,b) >= .36 and (a+b)/2 >= .53 and abs(x0-x1) <= 6 and abs(y0-y1) <= 17:
                    confirmed.append((side, round((depth+1)*ppm/8)))
    distinct = set(confirmed)
    return distinct.pop() if len(distinct) == 1 else None


def _matched_fold_contact(view, row, ppm):
    """Find the retained paper past the narrow shadow of a confirmed shared fold."""
    px = lambda mm: max(1, round(mm*ppm))
    if row < px(.65) or view.shape[0]-row < px(1.4):
        return None
    span = view.shape[1]
    margin = round(.035*span)
    gray = cv2.cvtColor(np.ascontiguousarray(view[row-px(.65):row+px(1.40), margin:-margin, :3]),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)
    profiles = np.stack([np.median(part, axis=1) for part in np.array_split(gray, 26, axis=1)], axis=1)
    cut = px(.65)
    before = np.median(profiles[:px(.32)], axis=0)
    after = np.median(profiles[cut+px(.90):], axis=0)
    trough = profiles[cut-px(.10):cut+px(.44)].min(axis=0)
    depths = np.arange(px(.16), px(.72)+1)
    recovered = (profiles[cut+depths[:, None]+np.arange(px(.16))] > trough+.67*(after-trough)).all(axis=1)
    measured = depths[recovered.argmax(axis=0)]
    valid = (before > 224) & (after > 209) & (np.minimum(before, after)-trough > 26) & recovered.any(axis=0)
    if valid.sum() < 21 or min(group.sum() for group in np.array_split(valid, 3)) < 6:
        return None
    x = margin+(np.arange(len(valid))+.5)*(span-2*margin)/len(valid)
    fit = np.polyfit(x[valid], measured[valid], 1)
    error = measured[valid]-np.polyval(fit, x[valid])
    if np.quantile(abs(error), .90) > .16*ppm:
        return None
    return np.maximum(0, np.polyval(fit, np.arange(span)) + min(0, np.quantile(error, .20)))


def _mounted_inner_print(image, ppm):
    """Measure all four transitions from a uniform dark mount to printed grain."""
    px = lambda mm: max(1, round(mm*ppm))
    margins = []
    for side in range(4):
        view = np.rot90(image, side)
        edge = view[:px(6), round(.075*view.shape[1]):round(.93*view.shape[1]), :3]
        lab = cv2.cvtColor(np.ascontiguousarray(edge), cv2.COLOR_BGR2LAB).astype(np.float32)
        blocks = np.array_split(lab, 20, axis=1)
        grain = np.stack([(np.abs(block[:, 2:, 0]-block[:, :-2, 0])>7).mean(axis=1) for block in blocks], axis=1)
        pre = slice(px(.87), px(1.33))
        matte = np.stack([np.median(block[pre], axis=(0, 1)) for block in blocks])
        quiet = grain[pre].mean(axis=0)
        mount = (matte[:, 0] <= 65) & (np.linalg.norm(matte[:, 1:]-128, axis=1)<10) & (quiet<.20)
        if mount.sum() < 15:
            return None
        peaks = []
        for i in np.flatnonzero(mount):
            profile = grain[:, i]
            for y in range(px(1.5), px(5.2)):
                near = profile[y-px(.35):y-px(.07)].mean()
                far = profile[y+px(.10):y+px(.40)].mean()
                if far >= .31 and far-near >= .19 and near < .25:
                    peaks.append(y)
                    break
        if len(peaks) < 14 or np.ptp(np.quantile(peaks, [.13, .87])) > .65*ppm:
            return None
        margins.append(round(np.quantile(peaks, .16)-.10*ppm))
    return margins


def _mounted_inner_contact(image, margins, ppm):
    """Refine an oblique lip of a separately printed photo at the mount."""
    px = lambda mm: max(1, round(mm*ppm))
    contacts = []
    for side, cut in enumerate(margins):
        view = np.rot90(image, side)
        span = view.shape[1]
        margin = round(.08*span)
        pad = px(.64)
        if cut < pad:
            continue
        strip = np.ascontiguousarray(view[cut-pad:cut+px(1.18), margin:-margin, :3])
        light = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        blocks = np.array_split(light, 24, axis=1)
        profiles = np.stack([np.median(block, axis=1) for block in blocks], axis=1)
        grain = np.stack([np.mean(abs(block[:, 2:]-block[:, :-2])>7, axis=1) for block in blocks], axis=1)
        mount = np.median(profiles[:px(.55)], axis=0)
        peak = profiles[pad+px(.13):pad+px(.93)].max(axis=0)
        depths = np.arange(1, px(.65))
        rows = pad+depths
        lightens = profiles[rows]-mount >= np.maximum(8, .17*(peak-mount))
        follows = np.maximum(profiles[rows+px(.08)], profiles[rows+px(.17)])-profiles[rows] >= 12
        hits = lightens & follows & (grain[rows+px(.17)] >= .25)
        valid = hits.any(axis=0) & (mount < 62) & (peak-mount > 47) & (grain[:px(.51)].mean(axis=0) < .22)
        if valid.sum() < 20 or min(group.sum() for group in np.array_split(valid, 3)) < 6:
            continue
        contact = depths[hits.argmax(axis=0)]
        x = margin+(np.arange(len(valid))+.5)*(span-2*margin)/len(valid)
        fit = np.polyfit(x[valid], contact[valid], 1)
        line = np.polyval(fit, np.arange(span))
        error = contact[valid]-np.polyval(fit, x[valid])
        if np.ptp(line) < .16*ppm or np.quantile(abs(error), .90) > .11*ppm:
            continue
        line += min(0, np.quantile(error, .16))-.035*ppm
        if line.min() >= 1:
            contacts.append((side, line))
    return contacts


def _inner_stock_sliver(image, ppm):
    """Remove a thin pale seam that continues along a dark inside panel."""
    px = lambda mm: max(1, round(mm*ppm))
    for side in range(4):
        view = np.rot90(image, side)
        inset = round(.05*view.shape[1])
        gray = cv2.cvtColor(np.ascontiguousarray(view[:px(1.5), inset:-inset, :3]), cv2.COLOR_BGR2GRAY)
        profiles = np.stack([np.median(section, axis=1) for section in np.array_split(gray, 24, axis=1)], axis=1)
        outer = np.median(profiles[:px(.08)], axis=0)
        inner = np.median(profiles[px(.48):px(.90)], axis=0)
        depth = np.flatnonzero((np.arange(len(profiles)) >= px(.08)) & (np.arange(len(profiles)) <= px(.46)))
        decline = profiles[depth-1]-profiles[depth+1]
        chosen = depth[np.argmax(decline, axis=0)]
        valid = (outer >= 221) & (inner <= 82) & (decline.max(axis=0) >= 25)
        if valid.sum() < 21 or np.ptp(np.quantile(chosen[valid], [.1,.9])) > .14*ppm:
            continue
        return side, round(np.quantile(chosen[valid], .82)+.095*ppm)
    return None


def _striped_inner_contacts(image, flap_side, ppm):
    """Find where a continuous striped print meets the two ends of a fold."""
    px = lambda mm: max(1, round(mm*ppm))
    contacts = []
    for side in (flap_side, (flap_side+2)%4):
        view = np.rot90(image, side)
        margin = round(.07*view.shape[1])
        edge = np.ascontiguousarray(view[:px(3.2), margin:-margin, :3])
        gray = cv2.cvtColor(edge, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.int16)
        changes = np.abs(gray[:, 2:]-gray[:, :-2]) > 31
        strength = np.stack([block.mean(axis=1) for block in np.array_split(changes, 16, axis=1)], axis=1)
        deep = strength[px(1.7):] > .105
        if np.count_nonzero(deep.mean(axis=0) >= .9) < 14:
            continue
        run = px(.22)
        depths = np.arange(px(1.4))
        starts = (strength[depths[:, None]+np.arange(run)] > .105).all(axis=1)
        first = starts.argmax(axis=0)
        support = starts.any(axis=0) & (first >= px(.16))
        if support.sum() < 14 or min(group.sum() for group in np.array_split(support, 3)) < 4:
            continue
        periods = []
        max_lag = px(2.6)
        for block in np.array_split(gray[px(1.7):].astype(np.float32), 16, axis=1):
            if block.shape[1] < 2*max_lag:
                break
            sample = np.ascontiguousarray(block[:, :-max_lag])
            correlation = cv2.matchTemplate(np.ascontiguousarray(block), sample, cv2.TM_CCOEFF_NORMED)[0]
            lags = np.arange(px(.55), max_lag+1)
            lag = lags[np.argmax(correlation[lags])]
            if correlation[lag] >= .78:
                periods.append(lag)
        if len(periods) < 12 or np.ptp(np.quantile(periods, (.13, .87))) > .20*ppm:
            continue
        x = margin+(np.arange(16)+.5)*(view.shape[1]-2*margin)/16
        fit = np.polyfit(x[support], first[support], 1)
        error = first[support]-np.polyval(fit, x[support])
        if np.quantile(abs(error), .90) > .12*ppm:
            continue
        # Leave the full first printed line, including its antialiased edge.
        line = np.polyval(fit, np.arange(view.shape[1])) + min(0, np.quantile(error, .10)) - px(.12)
        if line.min() >= 1:
            contacts.append((side, line))
    return contacts


def _narrow_outer_seam(image, ppm, photos):
    """Confirm a narrow second contour against the exact release photograph."""
    from scan_discogs import matches

    h, w = image.shape[:2]
    scale = min(1., 1300/max(h, w))
    preview = cv2.resize(image[:, :, :3], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found = matches(preview, photos, with_coverage=True)
    for count, index, matrix, coverage in found:
        if count < 105 or coverage < .58 or not .1 < np.hypot(*matrix[:, 0]) < 4:
            continue
        ph, pw = photos[index].shape[:2]
        corners = np.float32([[[0, 0], [pw-1, 0], [pw-1, ph-1], [0, ph-1]]])
        bounds = cv2.transform(corners, cv2.invertAffineTransform(matrix))[0]/scale
        if np.any(bounds.min(axis=0) < -.8*ppm) or np.any(bounds.max(axis=0) > np.array([w,h])+.8*ppm):
            continue
        break
    else:
        return []
    probes = (bounds[:,1], w-1-bounds[:,0], h-1-bounds[:,1], bounds[:,0])
    results = []
    for side, positions in enumerate(probes):
        suggested = np.mean(np.sort(positions)[:2])
        if not .25*ppm <= suggested <= 1.15*ppm:
            continue
        rotated = np.rot90(image, side)
        gray = cv2.cvtColor(np.ascontiguousarray(rotated[:round(1.7*ppm), :, :3]), cv2.COLOR_BGR2GRAY)
        margin = round(.055*gray.shape[1])
        profiles = np.stack([np.median(block, axis=1)
                             for block in np.array_split(gray[:, margin:-margin], 24, axis=1)], axis=1)
        window = max(2, round(.10*ppm))
        y = np.arange(max(window, round(suggested-.30*ppm)), min(len(gray)-window-1, round(suggested+.26*ppm))+1)
        if not len(y):
            continue
        score = np.abs(profiles[y+window]-profiles[y-window])
        peak = np.argmax(score, axis=0)
        row = y[peak]
        support = score[peak, np.arange(len(peak))] >= 34
        if support.sum() < 15 or min(piece.sum() for piece in np.array_split(support, 3)) < 3:
            continue
        x = margin+(np.arange(len(peak))+.5)*(gray.shape[1]-2*margin)/len(peak)
        fit = np.polyfit(x[support], row[support], 1)
        error = abs(np.polyval(fit, x[support])-row[support])
        line = np.polyval(fit, np.arange(gray.shape[1]))
        if np.quantile(error, .85) <= .15*ppm and line.min() >= .10*ppm and line.max() <= 1.15*ppm:
            results.append((side,line))
    return results


def _apply_perimeter_mask(image, contacts):
    if not contacts:
        return image
    cut = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA) if image.shape[2] == 3 else image
    for side, line in contacts:
        alpha = np.rot90(cut[:, :, 3], side)
        rows = np.arange(int(np.ceil(line.max()))+1)
        coverage = np.rint(255*np.clip(rows[:, None]+.5-line, 0, 1)).astype(np.uint8)
        np.minimum(alpha[:len(rows)], coverage, out=alpha[:len(rows)])
    y, x = np.nonzero(cut[:, :, 3])
    return cut[y.min():y.max()+1, x.min():x.max()+1].copy()


def crop(path, dpi, part, *, edge_notes=None, paired_front=None, photos=None):
    if not dpi:
        return None
    from PIL import Image

    with Image.open(path) as source:
        corners = _source_outline(source, dpi)
        ppm = dpi/25.4
        if corners is None or not spined_panel_size(*dimensions(corners, ppm)):
            return None
        sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        w, h = round((sides[0]+sides[2])/2), round((sides[1]+sides[3])/2)
        target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        transform = cv2.getPerspectiveTransform(corners, target)
        image = cv2.cvtColor(np.asarray(source.convert('RGB')), cv2.COLOR_RGB2BGR)
    spined = not panel_size(*dimensions(corners, ppm), 'front')
    cut = _refine_panel_perimeter(image, transform, (w, h), ppm, spined=spined,
                                  inside=part == 'inside', edge_notes=edge_notes)
    if part in ('front', 'back') and not spined and photos:
        seams = _narrow_outer_seam(cut, ppm, photos())
        if seams:
            cut = _apply_perimeter_mask(cut, seams)
            if edge_notes is not None:
                edge_notes.extend({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                   'max_inset_px': round(float(line.max()), 2), 'kind': 'outer_seam'}
                                  for side, line in seams)
    if part == 'back':
        cut = _without_exposed_stock(cut, ppm)
        if paired_front and spined:
            from scan_dpi import read

            front_dpi = read(paired_front) or dpi
            front = crop(paired_front, front_dpi, 'front')
            shared = _duplicate_spine(cut, front, ppm, front_dpi/25.4) if front is not None else None
            if shared is not None:
                side, row = shared
                view = np.rot90(cut, side)
                fold = _matched_fold_contact(view, row, ppm)
                cut = np.rot90(view[row:], -side).copy()
                if edge_notes is not None:
                    edge_notes.append({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                       'max_inset_px': row, 'kind': 'duplicate_spine'})
                if fold is not None:
                    cut = _apply_perimeter_mask(cut, [(side, fold)])
                    if edge_notes is not None:
                        edge_notes.append({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                           'max_inset_px': round(float(fold.max()), 2), 'kind': 'spine_shadow'})
    if part == 'inside':
        folded = _interior_flap(cut, ppm)
        if folded is not None:
            side, row = folded
            cut = np.rot90(np.rot90(cut, side)[row:], -side).copy()
            if edge_notes is not None:
                edge_notes.append({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                   'max_inset_px': row, 'kind': 'inner_hinge'})
            mount = _mounted_inner_print(cut, ppm)
            if mount is not None:
                contact = _mounted_inner_contact(cut, mount, ppm)
                top, right, bottom, left = mount
                cut = cut[top:cut.shape[0]-bottom, left:cut.shape[1]-right].copy()
                if edge_notes is not None:
                    edge_notes.extend({'source_edge': side, 'max_inset_px': inset, 'kind': 'dark_mount'}
                                      for side,inset in zip(('top', 'right', 'bottom', 'left'), mount))
                trimmed = [(edge, line[mount[(edge+3)%4]:len(line)-mount[(edge+1)%4]])
                           for edge, line in contact]
                cut = _apply_perimeter_mask(cut, trimmed)
                if edge_notes is not None:
                    edge_notes.extend({'source_edge': ('top', 'right', 'bottom', 'left')[edge],
                                       'max_inset_px': round(float(line.max()), 2), 'kind': 'mount_contact'}
                                      for edge, line in trimmed)
            else:
                contact = _striped_inner_contacts(cut, side, ppm)
                cut = _apply_perimeter_mask(cut, contact)
                if edge_notes is not None:
                    edge_notes.extend({'source_edge': ('top', 'right', 'bottom', 'left')[edge],
                                       'max_inset_px': round(float(line.max()), 2), 'kind': 'inner_print'}
                                      for edge, line in contact)
        else:
            sliver = _inner_stock_sliver(cut, ppm)
            if sliver is not None:
                side, row = sliver
                cut = np.rot90(np.rot90(cut, side)[row:], -side).copy()
                if edge_notes is not None:
                    edge_notes.append({'source_edge': ('top', 'right', 'bottom', 'left')[side],
                                       'max_inset_px': row, 'kind': 'inner_stock'})
    return cut
