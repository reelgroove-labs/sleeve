"""Snijd staande scans van opengevouwen maxi-inserts op een paars scanvel of witte achtergrond uit."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from hoesje_uitsnijden import detect_outline, fit_edge, inset_edges, scan_dpi, trim_maxi_edges


def find_fold(preview, *, compact=False):
    height, width = preview.shape[:2]
    blue, green, red = np.moveaxis(preview.astype(np.int16), 2, 0)
    purple = (red-green > 2) & (blue-red > 8)
    closed = cv.morphologyEx(
        (~purple).astype(np.uint8), cv.MORPH_CLOSE,
        np.ones((1, max(3, round(width*.034))), np.uint8),
    )
    center = width//2
    flank = max(4, round(width*(.012 if compact else .025)))
    widest = (.96 if compact else .74)*width
    candidates = []
    for row, values in enumerate(closed):
        if not values[center]:
            continue
        left = np.flatnonzero(values[:center] == 0)
        right = np.flatnonzero(values[center:] == 0)
        if not len(left) or not len(right):
            continue
        a, b = left[-1]+1, right[0]+center
        if not (.34*width < b-a < widest and a >= flank and b+flank <= width):
            continue
        if purple[row, a-flank:a].mean() > .65 and purple[row, b:b+flank].mean() > .65:
            candidates.append((row, a, b))
    if not candidates:
        raise ValueError("Geen insert met paars aan weerszijden gevonden")
    rows = np.array(candidates)
    gaps = np.flatnonzero(np.diff(rows[:, 0]) > max(2, round(height*.004))) + 1
    runs = [run for run in np.split(rows, gaps) if len(run) >= height*.075]
    if not runs:
        raise ValueError("De rechte papierranden zijn onvoldoende zichtbaar")
    rows = runs[0]
    start = rows[0, 0]
    sample = rows[(rows[:, 0] > start+height*.03) & (rows[:, 0] < start+height*.15)]
    if not len(sample):
        raise ValueError("Kan de breedte van het papier niet bepalen")
    left, right = np.median(sample[:, 1:], axis=0)
    paper_width = right-left

    gray = cv.cvtColor(preview, cv.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray, (0, 0), 1.2)
    vertical_gradient = cv.Sobel(smooth, cv.CV_32F, 0, 1, ksize=3)/8
    columns = np.arange(round(left+.06*paper_width), round(right-.06*paper_width))
    positions = np.arange(round(start+.97*paper_width), round(start+1.23*paper_width))
    if not len(positions) or positions[-1]+paper_width*.025 >= height:
        raise ValueError("De verwachte vouw ligt te dicht bij de scanrand")
    slopes = np.linspace(-.04, .04, 33)
    center = columns.mean()
    samples = np.rint(
        positions[None, :, None] + slopes[:, None, None]*(columns-center)
    ).astype(np.int32)
    gradient = np.abs(vertical_gradient[samples, columns])
    scores = np.minimum(gradient, 20).mean(axis=2) + 8*(gradient > 4).mean(axis=2)
    angle, row = np.unravel_index(scores.argmax(), scores.shape)
    excluded = abs(positions-positions[row]) > max(4, round(height*.008))
    if scores[angle, row] < 11 or scores[angle, row] < 1.08*scores[:, excluded].max():
        raise ValueError("Geen eenduidige vouw gevonden")
    ends = np.array([left, right])
    y = positions[row] + slopes[angle]*(ends-center)
    return np.column_stack((ends, y)) / (width-1, height-1)


def white_insert_outline(preview):
    """Trace a detached, portrait maxi insert with a folded blank flap."""
    height, width = preview.shape[:2]
    gray = cv.cvtColor(preview, cv.COLOR_BGR2GRAY)
    foreground = (gray < min(240, round(np.percentile(gray, 80))-8)).astype(np.uint8)
    margin = width//10
    foreground[:, :margin] = foreground[:, -margin:] = 0
    foreground = cv.morphologyEx(foreground, cv.MORPH_CLOSE, np.ones((11,11), np.uint8))
    contours, _ = cv.findContours(foreground, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    parts = [part for part in contours if cv.contourArea(part) > width*height*.008]
    if not parts:
        raise ValueError("Geen duidelijke print of papierrand op wit gevonden")
    x, y, w, h = cv.boundingRect(np.vstack(parts))
    if not .67 < w/h < .91 or not .36 < w/width < .74:
        raise ValueError("Het silhouet past niet bij een losse maxi-insert op wit")

    smooth = cv.GaussianBlur(gray.astype(np.float32), (0,0), 1.2)
    gx = np.abs(cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=3)/8)
    gy = np.abs(cv.Sobel(smooth, cv.CV_32F, 0, 1, ksize=3)/8)
    sy, sx = y+h//2, x+w//2
    slopes = np.linspace(-.025,.025,21)
    a, b = round(y+.32*h), round(y+.94*h)
    right = fit_edge(gx, a, b, x+w-17, x+w+5, slopes, sy)
    left = fit_edge(gx, a, b, x-15, x+12, right[0]+np.linspace(-.004,.004,9), sy)
    a, b = round(x+.06*w), round(x+.94*w)
    top = fit_edge(gy.T, a, b, y-6, y+9, slopes, sx)
    bottom = fit_edge(gy.T, a, b, y+h-11, y+h+8, slopes, sx)
    fold = fit_edge(gy.T, a, b, round(top[1]+.149*w), round(top[1]+.21*w), slopes, sx)
    if min(right[2], top[2], fold[2]) < 4 or min(left[2], bottom[2]) < 1:
        raise ValueError("Rand of vouw op wit onvoldoende zichtbaar")
    slope, offset, _ = right
    spine = fit_edge(gx, round(top[1]+.04*w), round(top[1]+.22*w), offset-13, offset-3, [slope], sy)
    rows = np.arange(round(top[1]+.22*w), round(top[1]+.39*w))
    columns = np.rint(offset + slope*(rows-sy)).astype(int)
    spine_columns = np.rint(spine[1] + slope*(rows-sy)).astype(int)
    samples = np.arange(-1, 2)
    main = gx[rows[:,None], columns[:,None]+samples].max(axis=1).clip(0,16)
    narrow = gx[rows[:,None], spine_columns[:,None]+samples].max(axis=1).clip(0,16)
    steps = np.cumsum(narrow-main)
    step = rows[steps.argmax()]
    if spine[2] < 3 or steps.max()-steps.min() < 45:
        raise ValueError("De inkepingen zijn onvoldoende zichtbaar")
    # Use the step on the contrast-rich side to constrain the weak side.
    left_spine = (left[0], left[1]+right[1]-spine[1], left[2])

    def at_row(side, row):
        return side[1]+side[0]*(row-sy), row

    def corner(side, edge):
        k, x0, _ = side
        m, y0, _ = edge
        row = (y0 + m*(x0-k*sy-sx))/(1-m*k)
        return at_row(side, row)

    bevel = max(3, round(.016*w))
    points = np.float32([
        corner(left_spine,fold), corner(spine,fold),
        at_row(spine,step-bevel//2), at_row(right,step+bevel//2),
        corner(right,bottom), corner(left,bottom),
        at_row(left,step+bevel//2), at_row(left_spine,step-bevel//2),
    ])
    scale = np.float32([width-1,height-1])
    return points/scale, points[:2]/scale


def refine_white_notches(image, dpi):
    """Follow the inner edge of the scanner shadow beside each notch."""
    maximum = np.iinfo(image.dtype).max
    h, w = image.shape[:2]
    reach = max(10, round(1.7*dpi/25.4))
    strip_height = min(h//4, 4*reach)
    flank = round(w*.24)
    smoothing = max(2, round(.18*dpi/25.4))
    for corner in (image[:strip_height, -flank:], image[-strip_height:, -flank:][::-1]):
        alpha = corner[:, :, 3]
        opaque = alpha >= maximum//2
        start = np.argmax(opaque, axis=0)
        existing = np.flatnonzero(start > 1)
        if not len(existing):
            continue
        indices = np.arange(max(0, existing[0]-2*reach), flank)
        top = start[indices]
        gray = cv.cvtColor(corner, cv.COLOR_BGRA2GRAY).astype(np.float32)*(255/maximum)
        gray = cv.GaussianBlur(gray, (0,0), max(.7, dpi/480))
        baseline_rows = top[:,None]+np.arange(reach, 2*reach)
        baseline = np.median(gray[baseline_rows, indices[:,None]], axis=1)
        candidate_rows = top[:,None]+np.arange(reach)
        shadow = (gray[candidate_rows, indices[:,None]] < baseline[:,None]-7)
        shadow &= baseline[:,None] >= 235
        # A scanner shadow persists across neighboring pixels. Isolated
        # specks do not move the cut, even near the sloping segment.
        stable = cv.morphologyEx(shadow.astype(np.uint8), cv.MORPH_OPEN, np.ones((5,2),np.uint8))
        offsets = np.where(stable, np.arange(reach)+1, 0).max(axis=1)
        heights = top+offsets
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(heights, smoothing, mode="edge"), 2*smoothing+1,
        )
        heights = np.maximum(top, np.median(windows, axis=1).astype(int))
        # Keep the contour connected to the existing corner notch.
        added = heights > top
        groups = np.flatnonzero(np.diff(np.r_[False, added, False]))
        for first, last in groups.reshape(-1,2):
            if last-first < 2*smoothing or indices[last-1] < existing[0]-smoothing:
                heights[first:last] = top[first:last]
        changed = heights > top
        if not changed.any():
            continue
        shoulder = np.median(heights[indices >= round(.83*flank)])
        bevel_region = indices < existing[0] + 2*reach
        tip = np.quantile(heights[changed & bevel_region], .94) if (changed & bevel_region).any() else shoulder
        depth = max(shoulder, min(tip, shoulder+round(.55*reach)))
        reliable = changed & bevel_region & (heights >= 3) & (heights < depth-2)
        original_slope = (top > 2) & (top < np.median(top[-reach:])-2)
        if reliable.sum() < 5:
            reliable = original_slope
        if reliable.sum() < 5:
            continue
        points = np.column_stack((indices[reliable], heights[reliable])).astype(np.float32)
        vx, vy, px, py = cv.fitLine(points, cv.DIST_HUBER, 0, .01, .01).ravel()
        slope = np.clip(vy/max(vx, .001), .55, 1.65)
        fitted = np.clip(py+slope*(indices-px), 0, depth)
        fitted = np.maximum.accumulate(np.maximum(top, fitted))
        y = np.arange(strip_height)[:,None]
        coverage = np.clip(y-fitted[None,:]+.5, 0, 1)
        changed = fitted > top+.35
        columns = indices[changed]
        alpha[:,columns] = np.minimum(
            alpha[:,columns], (coverage[:,changed]*maximum).astype(image.dtype),
        )
    return image


def extend_backing_to_fold(preview, fold, *, compact=False):
    """Continue the observed side edges across a short gap in the backing."""
    height, width = preview.shape[:2]
    b, g, r = np.moveaxis(preview.astype(np.int16), 2, 0)
    purple = (r-g > 2) & (b-r > 8)
    flank = width//30 if compact else width//7
    flanks = purple[:, :flank].mean(axis=1) > .5
    flanks &= purple[:, -flank:].mean(axis=1) > .5
    fold_row = int(np.ceil(fold[:,1].max()*(height-1)))
    if flanks[max(0,fold_row-3):fold_row+1].all():
        return preview
    backed = np.flatnonzero(flanks[:fold_row+1])
    if not len(backed) or fold_row-backed[-1] > .14*width:
        raise ValueError("Het paarse vel eindigt te ver voor de vouw")
    edges = [[], []]
    middle = width//2
    for row in backed[-round(.16*width):]:
        left = np.flatnonzero(purple[row,:middle])
        right = np.flatnonzero(purple[row,middle:])
        if not len(left) or not len(right):
            continue
        a, b = left[-1]+1, right[0]+middle
        if width*.34 < b-a < width*(.96 if compact else .74):
            edges[0].append((row,a))
            edges[1].append((row,b))
    if len(edges[0]) < 12:
        raise ValueError("Buitenranden bij de vouw zijn onvoldoende zichtbaar")
    projected = []
    end = min(height,fold_row+4)
    for points in edges:
        vx, vy, px, py = cv.fitLine(np.float32(points), cv.DIST_HUBER, 0, .01, .01).ravel()
        if abs(vy/vx) > .06:
            raise ValueError("Buitenrand loopt te schuin om door te trekken")
        projected.append(np.rint(py+vy/vx*(np.arange(backed[-1]+1,end)-px)).astype(int))
    repaired = preview.copy()
    color = np.rint(np.median(preview[purple], axis=0)).astype(np.uint8)
    for row, left, right in zip(range(backed[-1]+1,end),*projected):
        repaired[row,:left] = repaired[row,right:] = color
    return repaired


def trim_fold_fringe(image, dpi, *, include_broad_shadow=True):
    """Remove a thin dark trace left along the straight fold edge."""
    maximum = np.iinfo(image.dtype).max
    ppm = dpi / 25.4
    reach = max(2, round(.13 * ppm))
    guard = max(2, round(.85 * ppm))
    edge = image[guard:-guard, :3 * reach, :3]
    if len(edge) < 70 or edge.shape[1] < 3 * reach:
        return image
    gray = cv.cvtColor(edge, cv.COLOR_BGR2GRAY).astype(np.float32) * (255 / maximum)
    profiles = np.stack([np.median(block, axis=0) for block in np.array_split(gray, 35)])
    paper = np.median(profiles[:, reach:3 * reach-1], axis=1)
    dark = profiles[:, :reach] <= paper[:, None] - 8
    confirmed = (paper >= 225) & dark[:, 0]
    if confirmed.sum() < 24 or min(chunk.sum() for chunk in np.array_split(confirmed, 3)) < 6:
        return image
    depths = np.max(np.where(dark[confirmed], np.arange(1, reach+1), 0), axis=1)
    trim = round(float(np.quantile(depths, .95)))
    # An antialiased paper/shadow boundary can leave one sparse dark column after a confirmed trim.
    if trim == reach and reach >= 2:
        sample = gray[:, trim:trim+3]
        reference = np.median(gray[:, trim+2:trim+6], axis=1)
        remains = (reference >= 225) & (reference - sample[:, 0] >= 8)
        next_column = (reference >= 225) & (reference - sample[:, 1] >= 8)
        if remains.mean() >= .025 and next_column.sum() <= .6 * remains.sum():
            trim += 1
    # A fold can cast a broader, shallow shadow behind the first dark trace.
    # Measure it only on a consistently pale, low-texture margin across the sheet.
    span = round(2.4 * ppm)
    if not include_broad_shadow or span < 12 or image.shape[1] < span:
        return image[:, trim:]
    wide = cv.cvtColor(image[guard:-guard, :span, :3], cv.COLOR_BGR2GRAY)
    wide = wide.astype(np.float32) * (255 / maximum)
    blocks = np.stack([np.median(block, axis=0) for block in np.array_split(wide, 35)])
    pale = np.median(blocks[:, 3*span//4:], axis=1)
    inner = blocks[:, span//6:3*span//4]
    clean = np.quantile(wide[:, trim:], .05, axis=0).min() >= 205
    has_shadow = ((pale >= 230) & (((pale[:, None] - inner) >= 5).sum(axis=1) >= round(.45 * ppm)))
    if clean and has_shadow.sum() >= 24 and min(b.sum() for b in np.array_split(has_shadow, 3)) >= 6:
        runs = (pale[has_shadow, None] - blocks[has_shadow] >= 4).mean(axis=0)
        depths = np.flatnonzero(runs[:3*span//4] >= .25)
        if depths.size and depths[-1] < 3*span//4 - 1:
            trim = max(trim, int(depths[-1])+1)
    return image[:, trim:]


def native_fold_points(scan, fold, dpi):
    """Confirm the detected fold on the unwarped scan at native resolution."""
    height, width = scan.shape[:2]
    ends = fold * (width - 1, height - 1)
    samples = np.linspace(.10, .90, 81)[:, None] * (ends[1] - ends[0]) + ends[0]
    reach = max(3, round(.45 * dpi / 25.4))
    offsets = np.arange(-reach, reach + 1)
    columns = np.repeat(samples[:, :1], len(offsets), axis=1)
    rows = samples[:, 1:] + offsets
    band = cv.remap(scan, columns.astype(np.float32), rows.astype(np.float32), cv.INTER_LINEAR)
    tones = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    tones *= 255 / np.iinfo(scan.dtype).max
    change = np.abs(tones[:, 4:] - tones[:, :-4])
    peaks = change.argmax(axis=1)
    supported = change[np.arange(len(samples)), peaks] >= 8
    shifts = offsets[peaks + 2]
    if not supported.any():
        return None
    supported &= np.abs(shifts - np.median(shifts[supported])) <= .22 * dpi / 25.4
    if min(np.count_nonzero(part) for part in np.array_split(supported, 3)) < 12:
        return None
    samples[:, 1] += shifts
    return samples[supported]


def crop_insert(scan, dpi, margin):
    height, width = scan.shape[:2]
    maximum = np.iinfo(scan.dtype).max
    preview = cv.resize(scan, (round(width*1000/height), 1000), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32)*(255/maximum)).astype(np.uint8)
    b, g, r = np.moveaxis(preview.astype(np.int16), 2, 0)
    purple = (r-g > 2) & (b-r > 8)
    outline_preview = cv.resize(scan, (round(width*1280/height), 1280), interpolation=cv.INTER_AREA)
    outline_preview = np.rint(outline_preview.astype(np.float32)*(255/maximum)).astype(np.uint8)
    backing_coverage = purple.mean()
    white_backing = backing_coverage < .23
    compact_outline = None
    if .04 < backing_coverage < .23:
        # A few millimetres of backing can still identify both paper
        # edges and the fold, even if it is a small fraction of the scan.
        candidates = []
        for quarter in (0, 2):
            probe = np.ascontiguousarray(np.rot90(preview, quarter))
            outline_probe = np.ascontiguousarray(np.rot90(outline_preview, quarter))
            try:
                crease = find_fold(probe, compact=True)
                detector = extend_backing_to_fold(outline_probe, crease, compact=True)
                geometry = detect_outline(detector, crease, compact_coloured=True)
                candidates.append((quarter, outline_probe, geometry, crease))
            except ValueError:
                continue
        if len(candidates) == 1:
            quarter, outline_preview, compact_outline, fold = candidates[0]
            if quarter:
                scan = cv.rotate(scan, cv.ROTATE_180)
            white_backing = False
    if compact_outline is not None:
        outline = compact_outline
    elif not white_backing:
        side_columns = np.r_[np.arange(preview.shape[1]//7), np.arange(preview.shape[1]*6//7,preview.shape[1])]
        coverage = purple[:,side_columns]
        if coverage[-200:].mean()-coverage[:200].mean() > .35:
            scan = cv.rotate(scan, cv.ROTATE_180)
            preview = cv.rotate(preview, cv.ROTATE_180)
            outline_preview = cv.rotate(outline_preview, cv.ROTATE_180)
        fold = find_fold(preview)
        detector_input = extend_backing_to_fold(outline_preview, fold)
        outline = detect_outline(detector_input, fold)
    else:
        normalized, fold = white_insert_outline(preview)
        outline = np.rint(normalized*(outline_preview.shape[1]-1, outline_preview.shape[0]-1)).astype(np.int32)
    points = np.float32(outline) * (width/outline_preview.shape[1], height/outline_preview.shape[0])
    x, y, w, h = cv.boundingRect(points.astype(np.float32))
    alpha = np.zeros((h, w), np.uint8)
    cv.fillPoly(alpha, [np.rint((points-(x, y))*16).astype(np.int32)], 255, cv.LINE_AA, shift=4)
    alpha = (alpha.astype(np.uint32)*maximum//255).astype(scan.dtype)
    cut = np.dstack((scan[y:y+h, x:x+w], alpha))
    cut, rectify = trim_maxi_edges(cv.rotate(cut, cv.ROTATE_90_CLOCKWISE), "rechts", return_transform=True)
    pixels = round(margin*dpi/25.4)
    if 2*pixels >= min(cut.shape[:2]):
        raise ValueError("Snijmarge is te groot voor de insert")
    cut, (inset_x, _) = inset_edges(cut, pixels, return_origin=True)
    if white_backing:
        cut = refine_white_notches(cut, dpi)
    if margin:
        candidate = trim_fold_fringe(cut, dpi)
        removed = cut.shape[1] - candidate.shape[1]
        if removed:
            physical = native_fold_points(scan, fold, dpi)
            if physical is not None:
                # The quarter-turn maps (source x, source y) to (bottom-y, x).
                rotated = np.column_stack((y + h - 1 - physical[:, 1], physical[:, 0] - x))
                fold_x = cv.perspectiveTransform(rotated[None].astype(np.float32), rectify)[0, :, 0]
                clearance = inset_x + removed - fold_x
                tolerance = .35 * dpi / 25.4
                if np.quantile(abs(clearance - pixels), .90) <= tolerance:
                    cut = candidate
                else:
                    # The broad shading can be real paper. Keep it while removing a separately
                    # measured thin dark fringe if it still respects the native fold position.
                    narrow = trim_fold_fringe(cut, dpi, include_broad_shadow=False)
                    narrow_clearance = inset_x + cut.shape[1] - narrow.shape[1] - fold_x
                    if np.quantile(abs(narrow_clearance - pixels), .90) <= tolerance:
                        cut = narrow

    marked = outline_preview.copy()
    cv.polylines(marked, [outline], True, (65,220,35), 2, cv.LINE_AA)
    fold_pixels = np.rint(fold*(marked.shape[1]-1, marked.shape[0]-1)).astype(int)
    cv.line(marked, tuple(fold_pixels[0]), tuple(fold_pixels[1]), (35,120,255), 2, cv.LINE_AA)
    return cut, marked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uitvoer", required=True, type=Path)
    parser.add_argument("--marge-mm", default=.5, type=float, help="Snijmarge naar binnen in mm")
    parser.add_argument("--dpi", type=float, help="Overschrijf de dpi uit de bronscan")
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.marge_mm) or args.marge_mm < 0:
        parser.error("--marge-mm moet nul of positief zijn")
    if args.dpi is not None and (not np.isfinite(args.dpi) or args.dpi <= 0):
        parser.error("--dpi moet positief zijn")
    args.uitvoer.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in args.scans:
        try:
            scan = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if scan is None or scan.ndim != 3 or scan.shape[2] != 3:
                raise ValueError("Een RGB-scan is vereist")
            dpi = args.dpi if args.dpi is not None else scan_dpi(path)
            cut, marked = crop_insert(scan, dpi, args.marge_mm)
            for suffix, image in (("insert", cut), ("controle", marked)):
                if not cv.imwrite(str(args.uitvoer/f"{path.stem}-{suffix}.png"), image):
                    raise ValueError("PNG kon niet worden opgeslagen")
            print(f"{path.name}: insert uitgesneden")
        except (ValueError, cv.error) as error:
            failed = True
            print(f"{path.name}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
