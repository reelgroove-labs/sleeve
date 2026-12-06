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
