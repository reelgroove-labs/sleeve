"""Snijd vierkante kartonnen cd-hoesjes uit scans, met behoud van scanoriëntatie."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from hoesje_uitsnijden import detect_outline, inset_edges, scan_dpi, trim_scan_fringe


def square_corners(outline):
    hull = cv.convexHull(outline.astype(np.float32))
    length = cv.arcLength(hull, True)
    for fraction in (.008, .015, .024):
        polygon = cv.approxPolyDP(hull, fraction*length, True).reshape(-1, 2)
        if len(polygon) == 4:
            break
    if len(polygon) != 4 or cv.contourArea(outline.astype(np.float32))/cv.contourArea(polygon) < .95:
        raise ValueError("Geen vier betrouwbare buitenhoeken gevonden")
    anchor = np.argmin(polygon.sum(axis=1))
    corners = np.roll(polygon, -anchor, axis=0)
    if corners[1, 0] < corners[-1, 0]:
        corners = corners[[0, 3, 2, 1]]
    sides = np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)
    if min(sides)/max(sides) < .85:
        raise ValueError("De gevonden contour is onvoldoende vierkant")
    return corners


def trim_card_stock(image, dpi):
    """Remove a narrow exposed light paper core along a straight cut edge."""
    maximum = np.iinfo(image.dtype).max
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY).astype(np.float32)*(255/maximum)
    depth = max(6, round(.58*dpi/25.4))
    block = max(24, round(2*dpi/25.4))

    def measure(edge):
        positions = range(0, edge.shape[1]-block+1, block//2)
        candidates = []
        for x in positions:
            profile = np.median(edge[:2*depth,x:x+block], axis=1)
            smooth = cv.GaussianBlur(profile[:,None], (1,5), .8).ravel()
            inner = np.median(smooth[depth:2*depth])
            peak = int(np.argmax(smooth[:max(3, depth//2)]))
            contrast = smooth[peak]-inner
            fall = smooth[peak:-1]-smooth[peak+1:]
            crossing = np.flatnonzero(smooth[peak:depth] <= inner+max(5, .15*contrast))
            if contrast < 17 or len(crossing) == 0 or np.max(fall[:depth-peak]) < 3.2:
                candidates.append(0)
                continue
            end = int(peak+crossing[0])
            if end < 3 or end > depth or smooth[0] < inner+4:
                candidates.append(0)
                continue
            candidates.append(end)
        reliable = []
        for index in range(len(candidates)-3):
            run = candidates[index:index+4]
            if min(run) > 0 and max(run)-min(run) <= max(2, round(depth*.30)):
                reliable.extend(run)
        # A core line tracks a sizeable part of the cut. Ignore short runs
        # that could come from a light shape in the printed artwork.
        if len(reliable)//4 < max(4, round(.14*len(candidates))):
            return 0
        return min(depth, round(np.quantile(reliable,.9))+1)

    top = measure(gray)
    right = measure(gray.T[::-1])
    bottom = measure(gray[::-1])
    left = measure(gray.T)
    h, w = image.shape[:2]
    return image[top:h-bottom,left:w-right], (top,right,bottom,left)


def protect_print(image, dpi):
    """Recognize sustained dark print that already reaches the cut edge."""
    maximum = np.iinfo(image.dtype).max
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY).astype(np.float32)*(255/maximum)
    unit = max(3, round(.5*dpi/25.4))
    block = max(24, round(2*dpi/25.4))

    def ink_reaches_edge(edge):
        count = edge.shape[1]//block
        if not count or edge.shape[0] < 5*unit:
            return False
        tiles = edge[:5*unit, :count*block].reshape(5*unit, count, block)
        rows = np.median(tiles, axis=2)
        outer = np.median(rows[:max(2,unit//2)], axis=0)
        inner = np.median(rows[unit:2*unit], axis=0)
        deep = np.median(rows[3*unit:5*unit], axis=0)
        continuous = ((outer < 110) & (inner < 115) & (deep < 140)
                      & (np.abs(outer-inner) < 30))
        return float(continuous.mean()) >= .20

    return tuple(ink_reaches_edge(edge) for edge in (gray,gray.T[::-1],gray[::-1],gray.T))


def fit_card_edge(band, ppm):
    """Distinguish a continuous cast shadow from the face of the card."""
    from jewelcase_uitsnijden import fit_edge

    line, samples = fit_edge(band, ppm)
    half_block = max(2, round(1.3 * ppm))
    before = max(2, round(.35 * ppm))
    after = max(before + 4, round(1.65 * ppm))
    recovery = []
    for x, y in samples:
        column, edge = round(x), round(y)
        if edge < before or edge + after >= len(band):
            continue
        band_slice = band[edge-before:edge+after+1, column-half_block:column+half_block]
        profile = np.median(band_slice, axis=(1, 2)).astype(np.float32)
        profile = cv.GaussianBlur(profile[:, None], (1, 5), .85).ravel()
        peak = int(np.argmax(np.gradient(profile)[before+2:])) + before + 2
        floor = profile[before:peak].min()
        if (profile[:max(2, before//2)].mean() - floor >= 22
                and np.median(profile[peak:]) - floor >= 38
                and np.gradient(profile)[peak] >= 5):
            recovery.append((x, y + peak - before))

    minimum = max(8, .75 * len(samples))
    if len(recovery) < minimum:
        return line, samples
    points = np.asarray(recovery)
    offsets = points[:, 1] - np.polyval(line, points[:, 0])
    keep = np.abs(offsets - np.median(offsets)) <= .22 * ppm
    points = points[keep]
    if len(points) < minimum or np.ptp(points[:, 0]) < .55 * band.shape[1]:
        return line, samples
    return np.polyfit(points[:, 0], points[:, 1], 1), points


def residual_shadow_inset(image, dpi):
    """Measure a narrow, sustained shadow that remains inside the card crop."""
    ppm = dpi / 25.4
    depth = max(10, round(1.1 * ppm))
    block = max(16, round(3 * ppm))
    tone = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    tone *= 255 / np.iinfo(image.dtype).max
    insets = []
    for side in range(4):
        edge = np.rot90(tone, side)
        measurements = []
        for x in range(block, edge.shape[1] - 2*block, block):
            profile = np.median(edge[:depth, x:x+block], axis=1)
            plateau = np.median(profile[round(.65*depth):round(.96*depth)])
            monotone = np.mean(np.diff(profile[:max(4, round(.5*depth))]) >= -2) > .70
            if plateau >= 115 and plateau - profile[0] >= 45 and monotone:
                clean = np.flatnonzero(profile >= plateau-15)
                if len(clean):
                    measurements.append(int(clean[0]))
        if len(measurements) < max(8, round(.22 * edge.shape[1] / block)):
            insets.append(0)
            continue
        low, high = np.percentile(measurements, (10, 90))
        inset = round(float(np.quantile(measurements, .80)))
        insets.append(inset if high-low <= .25*ppm and 0 < inset <= .60*ppm else 0)
    return tuple(insets)


def crop_card(scan, dpi, margin):
    """Measure the paper at full resolution and apply the inset once."""
    from jewelcase_uitsnijden import paper_geometry

    try:
        matrix, (width, height), _ = paper_geometry(scan, dpi, margin, edge_fit=fit_card_edge)
        if min(width, height) / max(width, height) < .95:
            raise ValueError("De gemeten papierranden vormen geen vierkant hoesje")
    except ValueError:
        return crop_card_from_outline(scan, dpi, margin)

    side = min(width, height)
    # Equalize the axes in the warp without cutting an additional strip.
    square_scale = np.diag(((side - 1) / (width - 1), (side - 1) / (height - 1), 1.))
    matrix = square_scale @ matrix
    cut = cv.warpPerspective(scan, matrix, (side, side), flags=cv.INTER_CUBIC)
    top, right, bottom, left = residual_shadow_inset(cut, dpi) if margin else (0, 0, 0, 0)
    if any((top, right, bottom, left)):
        end = side - 1
        tight = np.float32([[left, top], [end-right, top],
                            [end-right, end-bottom], [left, end-bottom]])
        square = np.float32([[0, 0], [end, 0], [end, end], [0, end]])
        matrix = cv.getPerspectiveTransform(tight, square) @ matrix
        cut = cv.warpPerspective(scan, matrix, (side, side), flags=cv.INTER_CUBIC)
    source_height, source_width = scan.shape[:2]
    scale = min(1, 1600 / max(source_height, source_width))
    check = cv.resize(scan, (round(source_width * scale), round(source_height * scale)),
                      interpolation=cv.INTER_AREA)
    maximum = np.iinfo(scan.dtype).max
    check = np.rint(check.astype(np.float32) * (255 / maximum)).astype(np.uint8)
    box = np.float32([[[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]]])
    corners = cv.perspectiveTransform(box, np.linalg.inv(matrix))[0]
    corners *= (check.shape[1] / source_width, check.shape[0] / source_height)
    cv.polylines(check, [np.rint(corners).astype(np.int32)], True, (65, 220, 35), 2, cv.LINE_AA)
    return cut, check, (top, right, bottom, left), (False, False, False, False)


def crop_card_from_outline(scan, dpi, margin):
    height, width = scan.shape[:2]
    maximum = np.iinfo(scan.dtype).max
    scale = min(1, 1600/max(height,width))
    preview = cv.resize(scan, (round(width*scale),round(height*scale)), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32)*(255/maximum)).astype(np.uint8)
    outline = detect_outline(preview)
    corners = square_corners(outline)
    points = corners * np.float32((width/preview.shape[1], height/preview.shape[0]))
    side = round(np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1).mean())
    pixels = round(margin*dpi/25.4)
    if 2*pixels >= side:
        raise ValueError("Snijmarge is te groot voor de hoes")
    target = np.float32([[0,0],[side-1,0],[side-1,side-1],[0,side-1]])
    transform = cv.getPerspectiveTransform(points, target)
    cut = cv.warpPerspective(scan, transform, (side,side))
    rgba = cv.cvtColor(cut, cv.COLOR_BGR2BGRA)
    rgba = inset_edges(rgba, pixels)
    corrections = (0,0,0,0)
    protected = (False,False,False,False)
    if pixels:
        _, fringe = trim_scan_fringe(rgba, dpi)
        _, stock = trim_card_stock(rgba, dpi)
        protected = protect_print(rgba, dpi)
        corrections = tuple(0 if keep else max(a,b) for a,b,keep in zip(fringe,stock,protected))
        top,right,bottom,left = corrections
        h,w = rgba.shape[:2]
        rgba = rgba[top:h-bottom,left:w-right]
    # The original card is square. The independently selected edge crops
    # can differ slightly; equalize the axes without further cutting a side.
    height,width = rgba.shape[:2]
    side = min(height,width)
    result = cv.resize(rgba[:,:,:3], (side,side), interpolation=cv.INTER_AREA) if height != width else rgba[:,:,:3].copy()
    check = preview.copy()
    cv.polylines(check, [np.rint(corners).astype(np.int32)], True, (65,220,35), 2, cv.LINE_AA)
    return result, check, corrections, protected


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
            dpi = args.dpi if args.dpi is not None else (scan_dpi(path) if args.marge_mm else 1)
            cut, check, corrections, protected = crop_card(scan, dpi, args.marge_mm)
            for suffix, image in (("karton",cut),("controle",check)):
                if not cv.imwrite(str(args.uitvoer/f"{path.stem}-{suffix}.png"), image):
                    raise ValueError("PNG kon niet worden opgeslagen")
            print(f"{path.name}: {cut.shape[1]} × {cut.shape[0]} px, extra boven/rechts/onder/links {corrections} px; drukwerk tot rand {protected}")
        except (ValueError, cv.error) as error:
            failed = True
            print(f"{path.name}: {error}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
