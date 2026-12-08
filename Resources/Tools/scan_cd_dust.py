"""Optional, localized cleanup of bright specks on dark CD scan areas."""
import json
from pathlib import Path
import struct
import sys

import cv2 as cv
import numpy as np


PRESETS = {
    'light': (12, 24, 32, 10, 80),
    'medium': (9, 18, 60, 13, 350),
    'strong': (6, 13, 90, 16, None),
}


def remove_dust(image, dpi, strength):
    """Return image and number of regions, leaving alpha and print edges intact."""
    if strength not in PRESETS or image.ndim != 3 or image.shape[2] != 4 or dpi <= 0:
        return image, 0
    maximum = np.iinfo(image.dtype).max
    rgb = image[:, :, :3].copy()
    view = np.rint(rgb.astype(np.float32) * (255 / maximum)).astype(np.uint8)
    gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY)
    scale = dpi / 600
    median_size = max(5, min(31, round(7 * scale) * 2 + 1))
    base = cv.medianBlur(gray, median_size)
    edge_gap = max(5, round(.65 * dpi / 25.4))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * edge_gap + 1, 2 * edge_gap + 1))
    variation = cv.subtract(cv.dilate(base, disk), cv.erode(base, disk))
    stable = variation <= 10
    opaque = (image[:, :, 3] == maximum).astype(np.uint8)
    interior = cv.distanceTransform(opaque, cv.DIST_L2, 5) > edge_gap
    blue, green, red = np.moveaxis(view.astype(np.int16), 2, 0)
    colored = ((green-blue >= 15) & (red-blue >= 18)).astype(np.uint8)
    edges = cv.Canny(cv.GaussianBlur(gray, (0, 0), max(.8, 1.1 * scale)), 9, 22)
    _, edge_ids, edge_stats, _ = cv.connectedComponentsWithStats(edges)
    long_edges = ((edge_stats[:, cv.CC_STAT_AREA] >= max(18, round(32 * scale)))[edge_ids]
                  & (edge_ids != 0)).astype(np.uint8)
    protected = cv.dilate(colored | long_edges, disk) != 0
    zone = stable & interior & (base < 42) & ~protected

    threshold, peak, max_area, max_span, max_regions = PRESETS[strength]
    delta = cv.subtract(gray, base)
    _, ids, stats, _ = cv.connectedComponentsWithStats(((delta >= threshold) & zone).astype(np.uint8))
    mask = np.zeros_like(gray)
    candidates = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (max(2, round(2 * scale**2)) <= area <= max(4, round(max_area * scale**2))
                and max(w, h) <= max(4, round(max_span * scale))):
            continue
        selected = ids[y:y+h, x:x+w] == i
        contrast = int(delta[y:y+h, x:x+w][selected].max())
        if contrast >= peak:
            candidates.append((contrast, i, x, y, w, h))
    if max_regions is not None and len(candidates) > max_regions:
        candidates = sorted(candidates, reverse=True)[:max_regions]
    for _, i, x, y, w, h in candidates:
        mask[y:y+h, x:x+w][ids[y:y+h, x:x+w] == i] = 255
    brush = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    mask = cv.dilate(mask, brush)
    mask[~zone] = 0

    fiber_count = 0
    if strength == 'strong' and np.any(interior) and np.median(gray[interior]) <= 35:
        # The speck detector protects long edges, including those of dust fibers.
        # Look for narrow isolated traces on flat, neutral print in a separate pass.
        local_span = max(3, round(7 * scale) | 1)
        footprint = cv.getStructuringElement(cv.MORPH_ELLIPSE, (local_span, local_span))
        local_variation = cv.subtract(cv.dilate(base, footprint), cv.erode(base, footprint))
        print_colour = cv.blur(colored.astype(np.float32), (local_span, local_span)) >= .12
        ink_edges = cv.Canny(cv.GaussianBlur(gray, (0, 0), max(1.6, 2 * scale)), 12, 30)
        _, ink_ids, ink_stats, _ = cv.connectedComponentsWithStats(ink_edges)
        continuous = ((ink_stats[:, cv.CC_STAT_AREA] >= max(25, round(85 * scale)))[ink_ids]
                      & (ink_ids != 0))
        keep = cv.dilate((print_colour | continuous).astype(np.uint8), footprint) != 0
        shadow = (variation <= 16) & (local_variation <= 13) & interior & (base < 42) & ~keep
        fibers, fiber_count = fiber_mask(delta, shadow, scale)
        mask |= fibers
    count = len(candidates) + fiber_count
    if not count:
        return image, 0
    radius = max(1, round(3 * scale))
    return inpaint_regions(image, mask, radius), count


def fiber_mask(delta, zone, scale):
    signal = ((delta >= 4) & zone).astype(np.uint8)
    _, ids, stats, _ = cv.connectedComponentsWithStats(signal)
    mask = np.zeros_like(delta)
    count = 0
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (10 * scale <= max(w, h) <= 95 * scale and 10 * scale**2 <= area <= 280 * scale**2):
            continue
        selected = ids[y:y+h, x:x+w] == i
        contrast = delta[y:y+h, x:x+w][selected]
        if contrast.max() < 11:
            continue
        ys, xs = np.nonzero(selected)
        points = np.column_stack((xs, ys)).astype(np.float32)
        _, eigenvectors, _ = cv.PCACompute2(points, mean=None)
        along, across = np.ptp(points @ eigenvectors.T, axis=0)
        aspect = 1.8 if contrast.max() >= 40 else 3.5
        if along < max(aspect * across, 10 * scale) or across > 8 * scale:
            continue
        pad = max(2, round(3 * scale))
        left, top = max(0, x-pad), max(0, y-pad)
        right, bottom = min(delta.shape[1], x+w+pad), min(delta.shape[0], y+h+pad)
        core = (ids[top:bottom, left:right] == i).astype(np.uint8)
        border = cv.dilate(core, np.ones((2*pad+1, 2*pad+1), np.uint8)) != 0
        surround = border & (core == 0)
        if np.mean(zone[top:bottom, left:right][border]) < .90 or np.mean(signal[top:bottom, left:right][surround]) > .18:
            continue
        grown = cv.dilate(core, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
        mask[top:bottom, left:right] |= grown * 255
        count += 1
    return mask, count


def inpaint_regions(image, mask, radius):
    rgb = np.ascontiguousarray(image[:, :, :3])
    if rgb.dtype == np.uint8:
        fixed = cv.inpaint(rgb, mask, radius, cv.INPAINT_TELEA)
    else:
        fixed = cv.merge([cv.inpaint(channel, mask, radius, cv.INPAINT_TELEA)
                          for channel in cv.split(rgb)])
    out = image.copy()
    out[mask != 0, :3] = fixed[mask != 0]
    return out


def remove_marked(image, strokes):
    """Apply short, user-selected strokes in the processed PNG's coordinates."""
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError('Choose an already cropped CD PNG with transparency.')
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= 256:
        raise ValueError('Mark at least one spot, up to 256 per edit.')
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for stroke in strokes:
        radius = stroke.get('radius')
        points = np.asarray(stroke.get('points'), dtype=float)
        if (type(radius) is not int or not 1 <= radius <= 12 or points.ndim != 2 or points.shape[1] != 2
                or not 1 <= len(points) <= 1024 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points > 1)):
            raise ValueError('A dust mark falls outside the image or exceeds the brush size.')
        pixels = np.rint(points * (w - 1, h - 1)).astype(np.int32)
        if len(pixels) > 1:
            cv.polylines(mask, [pixels], False, 255, 2 * radius)
        cv.circle(mask, tuple(pixels[0]), radius, 255, -1)
        cv.circle(mask, tuple(pixels[-1]), radius, 255, -1)
    maximum = np.iinfo(image.dtype).max
    mask[image[:, :, 3] != maximum] = 0
    count = int(np.count_nonzero(mask))
    if not count:
        raise ValueError('Mark a spot inside the opaque surface of the CD.')
    if count > .015 * np.count_nonzero(image[:, :, 3] == maximum):
        raise ValueError('Keep an edit to small spots and short fibers.')
    return inpaint_regions(image, mask, 3), count


def write_png(path, image, original):
    """Preserve the source PNG's density and color description."""
    source = original.read_bytes()
    chunks = []
    pos = 8
    while pos + 12 <= len(source):
        length, kind = struct.unpack_from('>I4s', source, pos)
        end = pos + 12 + length
        if kind in (b'IDAT', b'IEND') or end > len(source):
            break
        if kind in (b'gAMA', b'cHRM', b'sRGB', b'iCCP', b'pHYs'):
            chunks.append(source[pos:end])
        pos = end
    ok, encoded = cv.imencode('.png', image)
    if not ok:
        raise OSError('Could not encode the cleaned CD.')
    data = encoded.tobytes()
    with path.open('wb') as output:
        output.write(data[:33])
        output.writelines(chunks)
        output.write(data[33:])

if __name__ == '__main__':
    request = json.loads(Path(sys.argv[1]).read_text())
    source = Path(request['source'])
    image = cv.imread(str(source), cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('The processed CD could not be opened.')
    result, _ = remove_marked(image, request['strokes'])
    write_png(Path(request['preview']), result, source)
