"""Recheck a deep edge trim on a flat CD card against the full scan."""

import cv2
import numpy as np


def side_bands(image, bounds, reach):
    """Top, right, bottom, left. The row axis goes from lid to print."""
    l, t, r, b = bounds
    return (image[t-reach:t+reach+1, l:r],
            image[t:b, r-1-reach:r+reach][:, ::-1].transpose(1, 0, 2),
            image[b-1-reach:b+reach, l:r][::-1],
            image[t:b, l-reach:l+reach+1].transpose(1, 0, 2))


def paper_edge(band, ppm):
    """Find a straight transition, allowing a shadow before the card."""
    center = len(band) // 2
    measured = []
    for section in np.array_split(band, 24, axis=1)[1:-1]:
        profile = np.median(section, axis=1).astype(np.float32)
        smooth = cv2.GaussianBlur(profile[:, None], (1, 0), sigmaX=.06*ppm, sigmaY=.06*ppm)[:, 0]
        grad = np.gradient(smooth, axis=0)
        strength = np.linalg.norm(grad, axis=1)
        radius = max(2, round(.10*ppm))
        maxima = cv2.dilate(strength[:, None], np.ones((2*radius+1, 1), np.uint8))[:, 0]
        positions = np.arange(len(strength))
        eligible = (positions >= center-.65*ppm) & (positions <= center+1.6*ppm)
        peaks = np.flatnonzero(eligible & (strength == maxima) & (strength >= 4))
        if not len(peaks):
            continue
        peak = peaks[np.argmax(strength[peaks])]
        # A lid shadow darkens then recovers at the card. Only use the
        # inner transition if there is a substantial, nearby recovery.
        luma = grad.mean(axis=1)
        inward = peaks[(peaks > peak) & (peaks <= peak+.95*ppm) &
                       (luma[peaks] > 4) & (strength[peaks] >= .75*strength[peak])]
        if luma[peak] < -4 and len(inward):
            peak = inward[0]
        measured.append(peak-center)
    if len(measured) < 3:
        return None
    samples = np.asarray(measured)
    near = np.abs(samples[:, None]-samples[None, :]) <= .24*ppm
    best = near[np.argmax(near.sum(axis=1))]
    if best.sum() < max(3, .50*len(samples)):
        return None
    return float(np.median(samples[best]))


def recover_print_margin(image, bounds, trimmed, ppm):
    """Recover artwork lost to a deep trim and inset from measured edges."""
    if max(trimmed) < 1.4*ppm:
        return None
    l, t, r, b = bounds
    reach = round(2.1*ppm)
    if min(l, t, image.shape[1]-r, image.shape[0]-b) < reach:
        return None
    bands = side_bands(image, bounds, reach)
    for side, (band, depth) in enumerate(zip(bands, trimmed)):
        if depth < 1.4*ppm:
            continue
        # Printed colour that is already present just inside the original
        # edge and continues beyond the trim cannot be neutral lid shadow.
        inner = band[reach:reach+round(.45*ppm)]
        chroma = np.ptp(inner, axis=2)
        if np.mean(chroma > 50) >= .20:
            break
    else:
        return None
    offsets = [paper_edge(band, ppm) for band in bands]
    if any(v is None for v in offsets):
        return None
    measured = tuple(round(v+.5*ppm) for v in offsets)
    # This correction uses pixels inside the original rectangle only.
    if min(measured) < 0 or trimmed[side] - measured[side] < .5*ppm:
        return None
    return measured, offsets


def preserve_card_print(image, bounds, trimmed, ppm):
    """Reduce a deep trim only when a measured card edge and continuous ink support it."""
    reach = round(2.6 * ppm)
    left, top, right, bottom = bounds
    if max(trimmed) < .7 * ppm or min(left, top, image.shape[1] - right, image.shape[0] - bottom) < reach:
        return trimmed
    from kartonnen_single import edge_shadow_inset, fit_card_edge

    px = lambda mm: max(1, round(mm * ppm))
    result = list(trimmed)
    for side, (band, trim) in enumerate(zip(side_bands(image, bounds, reach), trimmed)):
        if not px(.7) <= trim < reach - px(.35):
            continue
        try:
            line, samples = fit_card_edge(band, ppm)
        except ValueError:
            continue
        if len(samples) < 12:
            continue
        columns = np.arange(band.shape[1])
        edge = np.polyval(line, columns)
        if np.ptp(edge) > .45 * ppm:
            continue
        independent = paper_edge(band, ppm)
        if independent is None or abs(np.median(edge) - reach - independent) > .45 * ppm:
            continue
        inset = max(0, int(np.ceil(edge.max() - reach + .12 * ppm)))
        if trim - inset < px(.48) or edge.min() < 0 or edge.max() + px(.44) >= len(band):
            continue
        lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB).astype(np.float32)
        edge_rows = np.rint(edge).astype(int)[None, :] + np.arange(px(.22), px(.44))[:, None]
        at_edge = lab[edge_rows, columns]
        cut = reach + trim
        outside = lab[cut-px(.33):cut-px(.06)]
        inside = lab[cut+px(.06):cut+px(.33)]
        profiles = [cv2.GaussianBlur(np.median(rows, axis=0)[None], (0, 1), sigmaX=px(.10))[0]
                    for rows in (at_edge, outside, inside)]
        detail = [p - cv2.GaussianBlur(p[None], (0, 1), sigmaX=px(2.2))[0] for p in profiles]
        amount = [np.linalg.norm(p, axis=1) for p in detail]
        # A printed stroke can be paler near the cut face. Compare its
        # contrast with the surrounding print on both sides of the snip.
        continuity = np.linalg.norm(profiles[1] - profiles[2], axis=1) < 13
        continuity &= (amount[0] > 15) & (amount[1] > 14) & (amount[2] > 14)
        continuity &= (detail[0] * detail[2]).sum(axis=1) > .70 * amount[0] * amount[2]
        guard = px(3)
        continuity[:guard] = continuity[-guard:] = False
        runs = np.flatnonzero(np.diff(np.r_[False, continuity, False])).reshape(-1, 2)
        if not any(px(.30) <= end - start <= px(6) for start, end in runs):
            continue
        # If the proposed cut again contains a sustained shadow, keep the old edge.
        exposed = band[reach + inset:reach + inset + px(1.1)]
        if not edge_shadow_inset(cv2.cvtColor(exposed, cv2.COLOR_BGR2GRAY), ppm):
            result[side] = inset
    return tuple(result)


def recover_spread_print(image, bounds, trimmed, ppm):
    """Recover a spread's printed face when a parallel trim crossed its measured edge."""
    from kartonnen_single import fit_card_edge

    reach = round(2.6 * ppm)
    left, top, right, bottom = bounds
    if min(left, top, image.shape[1] - right, image.shape[0] - bottom) < reach:
        return trimmed, {}
    amounts = list(trimmed)
    repairs = {}
    px = lambda mm: max(1, round(mm * ppm))
    for side, (band, trim) in enumerate(zip(side_bands(image, bounds, reach), trimmed)):
        if not px(.7) <= trim < reach - px(.35):
            continue
        try:
            line, samples = fit_card_edge(band, ppm)
        except ValueError:
            continue
        width = band.shape[1]
        if len(samples) < 12 or np.ptp(samples[:, 0]) < .72 * width:
            continue
        columns = np.arange(width)
        edge = np.polyval(line, columns)
        depth = edge - reach
        independent = paper_edge(band, ppm)
        if (independent is None or abs(np.median(depth) - independent) > .20 * ppm
                or np.ptp(depth) > .30 * ppm or np.min(depth) < 0
                or trim - np.max(depth) < .20 * ppm):
            continue
        rows = np.rint(edge).astype(int)
        light = band.mean(axis=2)
        recovery = light[rows + px(.085), columns] - light[rows - px(.13), columns]
        # Verify the sharp rise out of a dark shadow along the whole edge.
        # A printed boundary or a local crease cannot define the entire cut.
        sections = np.array_split(recovery, 24)[1:-1]
        supported = np.array([np.median(section) >= 16 for section in sections])
        if supported.mean() < .80 or min(q.mean() for q in np.array_split(supported, 4)) < .65:
            continue
        lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB).astype(np.float32)
        ink_start = px(.085)
        ink_end = max(ink_start + 1, px(.21))
        near_edge = np.median(lab[rows[None, :] + np.arange(ink_start, ink_end)[:, None], columns], axis=0)
        cut = reach + trim
        retained = np.median(lab[cut+1:cut+px(.17)+1], axis=0)
        detail = []
        for profile in (near_edge, retained):
            smooth = cv2.GaussianBlur(profile[None], (0, 1), sigmaX=px(.10))[0]
            detail.append(smooth - cv2.GaussianBlur(smooth[None], (0, 1), sigmaX=px(2.0))[0])
        before, after = detail
        contrast_before, contrast_after = map(lambda a: np.linalg.norm(a, axis=1), detail)
        ink = ((contrast_before > 12) & (contrast_after > 12)
               & ((before * after).sum(axis=1) > .75 * contrast_before * contrast_after))
        guard = px(3)
        ink[:guard] = ink[-guard:] = False
        segments = np.flatnonzero(np.diff(np.r_[False, ink, False])).reshape(-1, 2)
        if not any(px(.30) <= end - start <= px(6) for start, end in segments):
            continue
        # The sloped edge itself is retained. The newly exposed strip still
        # comes from the original rectified source, including its printed dots.
        cutline = depth + .05 * ppm
        amounts[side] = int(np.floor(np.min(cutline)))
        repairs[side] = cutline
    return tuple(amounts), repairs


def mask_spread_edges(crop, trimmed, repairs):
    """Apply the measured subpixel line only in the recovered outer strip."""
    if not repairs:
        return crop
    if crop.shape[2] == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    alpha = crop[:, :, 3]
    top, right, bottom, left = trimmed
    views = (alpha, alpha.T[::-1], alpha[::-1], alpha.T)
    for side, line in repairs.items():
        view = views[side]
        start = left if side in (0, 2) else top
        depths = line[start:start+view.shape[1]] - trimmed[side]
        height = int(np.ceil(np.max(depths))) + 1
        coverage = np.clip(np.arange(height)[:, None] + .5 - depths, 0, 1)
        view[:height] = np.minimum(view[:height], np.rint(255 * coverage).astype(np.uint8))
    return crop
