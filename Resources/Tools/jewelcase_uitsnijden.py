#!/usr/bin/env python3
"""Snijd jewelcase-drukwerk en cd's uit losse scans met OpenCV."""

import argparse
import struct
import sys
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np

from cd_uitsnijden import crop_disc, read_dpi
from hoesje_uitsnijden import detect_outline


def coarse_corners(scan):
    height, width = scan.shape[:2]
    scale = min(1., 1600 / max(height, width))
    preview = cv.resize(scan, (round(width * scale), round(height * scale)), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32) * (255 / np.iinfo(scan.dtype).max)).astype(np.uint8)
    outline = detect_outline(preview)
    hull = cv.convexHull(outline.astype(np.float32))
    perimeter = cv.arcLength(hull, True)
    for fraction in (.008, .015, .024):
        polygon = cv.approxPolyDP(hull, fraction * perimeter, True).reshape(-1, 2)
        if len(polygon) == 4:
            break
    if len(polygon) != 4 or cv.contourArea(outline) < .95 * cv.contourArea(polygon):
        raise ValueError('Geen gesloten rechthoek met vier duidelijke hoeken gevonden')

    corners = np.roll(polygon, -np.argmin(polygon.sum(axis=1)), axis=0)
    if corners[1, 0] < corners[-1, 0]:
        corners = corners[[0, 3, 2, 1]]
    corners *= np.float32((width / preview.shape[1], height / preview.shape[0]))
    return corners


def rectangle(corners):
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    w, h = np.rint((sides[:2] + sides[2:]) / 2).astype(int)
    return w, h, np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def edge_samples(band, ppm):
    """Measure sharp transitions along one side, with the backing first."""
    length = band.shape[1]
    samples = []
    step = max(1, round(3 * ppm))
    guard = max(1, round(5 * ppm))
    smooth_width = max(.9, .16 * ppm)
    for left in range(guard, length - guard - step + 1, step):
        profile = np.median(band[:, left:left+step], axis=1).astype(np.float32)
        smooth = cv.GaussianBlur(profile[:, None], (1, 0), sigmaX=.65, sigmaY=.65)[:, 0]
        gradient = np.gradient(smooth, axis=0)
        background = cv.GaussianBlur(gradient[:, None], (1, 0), sigmaX=smooth_width,
                                     sigmaY=smooth_width)[:, 0]
        strength = np.linalg.norm(gradient, axis=1)
        sharpness = np.linalg.norm(gradient - background, axis=1)
        radius = max(2, round(.10 * ppm))
        peaks = cv.dilate(strength[:, None], np.ones((2*radius+1, 1), np.uint8))[:, 0]
        candidates = np.flatnonzero((strength == peaks) & (sharpness >= 4) & (strength >= 8))
        candidates = candidates[(candidates > 2*radius) & (candidates < len(profile)-2*radius)]
        if not len(candidates):
            continue
        plausible = candidates[strength[candidates] >= max(10, .23 * strength[candidates].max())]
        if not len(plausible):
            continue
        edge = plausible[0]
        # A cast shadow has a gradual fall toward the card. Its recovery
        # can be sharper than the fall, even if the artwork is dark.
        before = max(0, edge-round(.36*ppm))
        recovery = candidates[(candidates > edge) & (candidates <= edge+.62*ppm)]
        edge_grad = gradient.mean(axis=1)
        shadow_fall = edge_grad[edge] < 0 and (
            smooth[before].mean() - smooth[max(before, edge-radius)].mean()
            > 1.3 * abs(edge_grad[edge])
        )
        if shadow_fall:
            for candidate in recovery:
                # A bright printed line can follow a dark card edge. A
                # nearly black plateau before a rise is already artwork.
                if edge_grad[candidate] > 0 and smooth[edge:candidate+1].mean(axis=1).min() < 45:
                    continue
                if strength[candidate] >= .75*strength[edge] and sharpness[candidate] >= sharpness[edge]:
                    edge = candidate
                    break
        samples.append((left + (step-1)/2, edge))
    return np.asarray(samples, dtype=np.float64).reshape(-1, 2)


def fit_edge(band, ppm):
    samples = edge_samples(band, ppm)
    if len(samples) < 6:
        raise ValueError('Te weinig meetpunten langs een papierrand')
    x, y = samples.T
    i, j = np.triu_indices(len(x), 1)
    apart = x[j]-x[i] > band.shape[1]*.25
    slopes = (y[j]-y[i])/(x[j]-x[i])
    slopes = slopes[apart & (np.abs(slopes) < .035)]
    tolerance = max(2, .15*ppm)
    options = []
    for slope in np.unique(np.r_[0., slopes]):
        offsets = y - slope*x
        counts = (np.abs(offsets[:, None] - offsets[None, :]) <= tolerance).sum(axis=1)
        k = counts.argmax()
        options.append((int(counts[k]), -offsets[k], slope))
    count, negative_offset, slope = max(options)
    keep = np.abs(y - (slope*x - negative_offset)) <= tolerance
    if count < max(6, .43*len(x)) or np.ptp(x[keep]) < .50*band.shape[1]:
        raise ValueError('Papierrand onvoldoende bevestigd over de lengte')
    return np.polyfit(x[keep], y[keep], 1), samples[keep]


def paper_geometry(scan, dpi, margin, *, edge_fit=fit_edge, coarse=None, fold_side=None,
                   flap_edge_fit=None, preview_border=cv.BORDER_CONSTANT):
    ppm = dpi / 25.4
    validate_jewelcase_size = coarse is None
    if coarse is None:
        coarse = coarse_corners(scan)
    w, h, box = rectangle(coarse)
    short, long = sorted((w / ppm, h / ppm))
    if validate_jewelcase_size and not (110 <= short <= 135 and (110 <= long <= 165 or 225 <= long <= 256)):
        raise ValueError(f'Onverwacht formaat voor jewelcase-drukwerk: {short:.1f} × {long:.1f} mm')

    p = max(8, round(3.2*ppm))
    transform = cv.getPerspectiveTransform(coarse, box + p)
    preview = cv.warpPerspective(scan, transform, (w+2*p, h+2*p), borderMode=preview_border)
    preview = np.rint(preview.astype(np.float32)*(255/np.iinfo(scan.dtype).max)).astype(np.uint8)
    bands = (preview[:2*p+1, p:p+w],
             preview[p:p+h, -(2*p+1):][:, ::-1].transpose(1, 0, 2),
             preview[-(2*p+1):, p:p+w][::-1],
             preview[p:p+h, :2*p+1].transpose(1, 0, 2))
    results = []
    for side, band in enumerate(bands):
        if side == fold_side:
            # The crease has already been found near the registered cover
            # seam. The opposite leaf can also have parallel print lines.
            radius = round(1.35 * ppm)
            (slope, intercept), points = edge_fit(band[p-radius:p+radius+1], ppm)
            points[:, 1] += p - radius
            results.append(((slope, intercept + p - radius), points))
        else:
            fit_side = flap_edge_fit if side == 3 and flap_edge_fit is not None else edge_fit
            results.append(fit_side(band, ppm))
    projected = []
    for side, ((slope, intercept), samples) in enumerate(results):
        span = w if side % 2 == 0 else h
        offset = lambda x: slope*x+intercept-p
        if side == 0:
            points = [(0, offset(0)), (span-1, offset(span-1))]
        elif side == 1:
            points = [(w-1-offset(0), 0), (w-1-offset(span-1), span-1)]
        elif side == 2:
            points = [(0, h-1-offset(0)), (span-1, h-1-offset(span-1))]
        else:
            points = [(offset(0), 0), (offset(span-1), span-1)]
        projected.append(np.cross(np.r_[points[0], 1], np.r_[points[1], 1]))

    def corner(i):
        point = np.cross(projected[i-1], projected[i])
        return point[:2]/point[2]

    corrected = np.float32([corner(i) for i in range(4)])
    corners = cv.perspectiveTransform((corrected+p)[None], np.linalg.inv(transform))[0]
    w, h, box = rectangle(corners)
    inset = margin*ppm
    cut_w, cut_h = round(w-2*inset), round(h-2*inset)
    if min(cut_w, cut_h) <= 0:
        raise ValueError('De marge is te groot voor deze scan')
    span = np.float32((w-1, h-1))
    # Symmetric subpixel inset, including when output dimensions round.
    fit = np.float32((cut_w-1, cut_h-1))/(span-2*inset)
    matrix = cv.getPerspectiveTransform(corners, np.float32((box-inset)*fit))
    return matrix, (cut_w, cut_h), (transform, results, p, w, h)


def crop_paper(scan, dpi, margin):
    matrix, size, _ = paper_geometry(scan, dpi, margin)
    return cv.warpPerspective(scan, matrix, size, flags=cv.INTER_CUBIC)


def _neutral_margin(band, slope, intercept, ppm):
    """Check that the proposed outside strip is neutral scanner backing along the edge."""
    height, width = band.shape[:2]
    columns = np.linspace(.13*width, .87*width, 48).astype(int)
    edge = slope*columns + intercept
    if np.quantile(edge, .1) < .25*ppm or np.quantile(edge, .9) > height-2:
        return False
    rows = np.rint(np.linspace(.05, .87, 13)[:, None]*(edge-.13*ppm)).astype(int)
    outside = band[rows.clip(0, height-1), columns].astype(np.float32)
    light = outside.mean(axis=2)
    neutral = np.median(np.ptp(outside, axis=2), axis=0) < 22
    smooth = np.ptp(light, axis=0) < 42
    return np.mean(neutral & smooth & (np.median(light, axis=0) > 116)) >= .80


def _initial_frame_edge(band, ppm):
    try:
        (slope, intercept), _ = fit_edge(band, ppm)
        if _neutral_margin(band, slope, intercept, ppm):
            return slope, intercept
    except ValueError:
        pass
    # Long, faint boundaries on light stock may be clearer after local contrast enhancement.
    width = band.shape[1]
    scale = min(1., 1150/width)
    gray = cv.cvtColor(cv.resize(band, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    enhanced = cv.createCLAHE(clipLimit=2., tileGridSize=(12, 3)).apply(gray)
    lines = cv.createLineSegmentDetector().detect(enhanced)[0]
    candidates = []
    if lines is not None:
        for x, y, end_x, end_y in lines.reshape(-1, 4)/scale:
            if abs(end_x-x) < .48*width:
                continue
            slope = (end_y-y)/(end_x-x)
            intercept = y-slope*x
            if abs(slope) <= .09 and _neutral_margin(band, slope, intercept, ppm):
                candidates.append((slope*width/2+intercept, slope, intercept))
    if candidates:
        _, slope, intercept = min(candidates)
        return slope, intercept
    return None


def _parallel_frame_edge(band, slope, ppm):
    """A colour change must repeat in most strips along the estimated paper axis."""
    height, width = band.shape[:2]
    columns = np.linspace(.12*width, .88*width, 110).astype(int)
    rows = np.rint(np.arange(height)[:, None]+slope*(columns-width/2)).astype(int)
    samples = band[rows.clip(0, height-1), columns].astype(np.float32)
    tones = np.median(samples, axis=1)
    step = max(1, round(.09*ppm))
    strength = np.linalg.norm(tones[2*step:]-tones[:-2*step], axis=1)
    peaks = cv.dilate(strength[:, None], np.ones((2*step+1, 1), np.uint8))[:, 0]
    edges = np.flatnonzero((strength == peaks) & (strength > 8))+step
    supported = []
    for edge in edges:
        if supported and edge-supported[0] > .55*ppm:
            break
        intercept = edge-slope*width/2
        if not _neutral_margin(band, slope, intercept, ppm):
            continue
        change = tones[edge+step]-tones[edge-step]
        directed = (samples[edge+step]-samples[edge-step]) @ (change/np.linalg.norm(change))
        if np.mean(directed >= 3) > .62:
            supported.append(edge)
    if supported:
        depth = max(supported, key=lambda e: strength[e-step])
        return slope, depth-slope*width/2
    return None


def _refine_parallel_edge(band, line, ppm):
    """Refit a faint boundary to local transitions after a parallel edge supplied its direction."""
    slope, intercept = line
    height, width = band.shape[:2]
    reach = max(5, round(1.5*ppm))
    near = max(1, round(.10*ppm))
    wide = max(near+1, round(.60*ppm))
    half = max(2, round(.32*ppm))
    points, concentration = [], []
    for x in np.linspace(.10*width, .90*width, 51).astype(int):
        center = round(slope*x+intercept)
        ys = np.arange(max(wide, center-reach), min(height-wide, center+reach+1))
        if not len(ys):
            continue
        profile = np.median(band[:, x-half:x+half+1], axis=1).astype(np.float32)
        profile = cv.GaussianBlur(profile[:, None], (1, 0), sigmaX=1, sigmaY=max(.8, .06*ppm))[:, 0]
        changes = profile[ys+near]-profile[ys-near]
        strength = np.linalg.norm(changes, axis=1)
        peak = int(strength.argmax())
        if strength[peak] < 8:
            continue
        y = ys[peak]
        direction = changes[peak]/strength[peak]
        broad_change = (profile[y+wide]-profile[y-wide]) @ direction
        concentration.append(strength[peak]/max(1., broad_change))
        points.append((x, y))
    if len(points) < 35:
        return line, True
    x, y = np.array(points).T
    fit = np.polyfit(x, y, 1)
    keep = abs(y-np.polyval(fit, x)) <= max(2, .22*ppm)
    if np.mean(keep) < .8 or np.ptp(x[keep]) < .65*width:
        return line, True
    corrected = np.polyfit(x[keep], y[keep], 1)
    if abs(corrected[0]-slope) > .015 or not _neutral_margin(band, *corrected, ppm):
        return line, True
    diffuse = np.median(np.asarray(concentration)[keep]) < .50
    return corrected, diffuse


def tight_paper_corners(scan, dpi, tray):
    """Measure tight jewel-case paper with three or four externally supported straight edges."""
    ppm = dpi/25.4
    h, w = scan.shape[:2]
    short, long = sorted((w/ppm, h/ppm))
    if not (115 <= short <= 142 and (146 <= long <= 166 if tray else long <= 137)):
        return None
    depth = round(14*ppm)
    strips = (scan[:depth], scan[:, -depth:][:, ::-1].transpose(1, 0, 2),
              scan[-depth:][::-1], scan[:, :depth].transpose(1, 0, 2))
    bands = [np.rint(strip.astype(np.float32)*(255/np.iinfo(scan.dtype).max)).astype(np.uint8)
             for strip in strips]
    first = [_initial_frame_edge(band, ppm) for band in bands]
    signs = (1, 1, -1, -1)
    slopes = [sign*line[0] for sign, line in zip(signs, first) if line is not None]
    if len(slopes) < 2:
        return None
    angle = float(np.median(slopes))
    lines = []
    missing, soft = [], []
    for side, (band, sign, fitted) in enumerate(zip(bands, signs, first)):
        slope = fitted[0] if fitted is not None and abs(fitted[0]-sign*angle) <= .012 else sign*angle
        line = _parallel_frame_edge(band, slope, ppm)
        if line is None:
            # A bright, neutral frame may still be scanner backing outside a broad
            # shadow. Leave that case to the existing paper-edge measurement.
            width = band.shape[1]
            rim = np.median(band[:max(1, round(.2*ppm)), width//8:7*width//8], axis=0)
            backing_like = (rim.mean(axis=1) > 190) & (np.ptp(rim, axis=1) < 22)
            if np.mean(backing_like) > .80:
                return None
            missing.append(side)
            line = (0., 0.)  # keep every available pixel at a source-limited edge
        elif fitted is None:
            line, diffuse = _refine_parallel_edge(band, line, ppm)
            if diffuse:
                soft.append(side)
        m, b = line
        if side == 0:
            lines.append([-m, 1, -b])
        elif side == 1:
            lines.append([1, m, b-w+1])
        elif side == 2:
            lines.append([m, 1, b-h+1])
        else:
            lines.append([1, -m, -b])
    if len(missing) > 1:
        return None
    corners = []
    for side in range(4):
        x, y, z = np.cross(lines[side-1], lines[side])
        point = np.array([x/z, y/z])
        if np.any(point < -.25) or np.any(point > [w-.75, h-.75]):
            return None
        corners.append(np.clip(point, [0, 0], [w-1, h-1]))
    corners = np.float32(corners)
    cw, ch, _ = rectangle(corners)
    short, long = sorted((cw/ppm, ch/ppm))
    if tray:
        valid = 113 <= short <= 123 and 145 <= long <= 155
    else:
        valid = 115 <= short <= 124 and long <= 125 and long-short <= 5
    return (corners, missing, soft) if valid else None


def crop_tight_jewel_paper(scan, dpi, part):
    measured = tight_paper_corners(scan, dpi, part in ('back', 'inlay'))
    if measured is None:
        return None
    corners, missing, soft = measured
    width, height, box = rectangle(corners)
    matrix = cv.getPerspectiveTransform(corners, box)
    cut = cv.warpPerspective(scan, matrix, (width, height), flags=cv.INTER_CUBIC)
    names = ('top', 'right', 'bottom', 'left')
    notes = [f'the {names[side]} paper edge could not be separated from the scan boundary; '
             'all available print on that side was retained' for side in missing]
    notes.extend(f'the {names[side]} paper edge has a gradual transition on the scan; '
                 'verify the cut at source resolution' for side in soft)
    return cut, notes


def crop_tight_tray_card(scan, dpi):
    """Preserve the full spine area on tightly framed jewelcase tray scans."""
    ppm = dpi / 25.4
    height, width = scan.shape[:2]
    short, long = sorted((width / ppm, height / ppm))
    if not (115 <= short <= 142 and 146 <= long <= 166):
        return None

    # Inspect the outer strip from the frame inward. An unconfirmed edge
    # must stay at the scan boundary rather than move to an interior fold.
    depth = round(12 * ppm)
    tiles = (scan[:depth], scan[:, -depth:][:, ::-1].transpose(1, 0, 2),
             scan[-depth:][::-1], scan[:, :depth].transpose(1, 0, 2))
    offsets = []
    uncertain = False
    for side, tile in enumerate(tiles):
        normalized = np.rint(tile.astype(np.float32) * (255 / np.iinfo(tile.dtype).max)).astype(np.uint8)
        try:
            (slope, intercept), points = fit_edge(normalized, ppm)
            depth_at_center = intercept + slope * (tile.shape[1] - 1) / 2
            # The short edges carry the spines. Require a light, uniform
            # strip outside a proposed cut on these edges.
            spine = (side % 2 == 1) == (width >= height)
            outside = normalized[:max(1, round(depth_at_center - ppm)), tile.shape[1]//4:3*tile.shape[1]//4]
            levels = cv.cvtColor(outside, cv.COLOR_BGR2GRAY)
            outside_backing = np.quantile(levels, .10) > 208 and np.std(levels) < 14
            if (abs(slope) * tile.shape[1] > .7 * ppm or
                    len(points) < .55 * tile.shape[1] / (3 * ppm) or
                    (spine and not outside_backing)):
                raise ValueError('Unconfirmed tray edge')
            offsets.append(max(0, round(depth_at_center)))
        except ValueError:
            offsets.append(0)
            uncertain = True
    top, right, bottom, left = offsets
    short, long = sorted(((width-left-right)/ppm, (height-top-bottom)/ppm))
    if not (112 <= short <= (133 if uncertain else 126) and 146 <= long <= (166 if uncertain else 158)):
        return None
    return scan[top:height-bottom, left:width-right].copy(), uncertain


def cut(scan, dpi, margin, part):
    if part != 'cd':
        try:
            return crop_paper(scan, dpi, margin), 'papier'
        except ValueError as error:
            if part == 'papier':
                raise
            paper_error = str(error)
    try:
        disc = crop_disc(scan, dpi)[0]
        if not all(112 <= pixels * 25.4 / dpi <= 122 for pixels in disc.shape[:2]):
            raise ValueError('De gevonden cirkel heeft geen cd-formaat')
        return disc, 'cd'
    except ValueError as error:
        if part == 'cd':
            raise
        raise ValueError(f'{paper_error}; cd: {error}') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scans', nargs='+', type=Path)
    parser.add_argument('--uitvoer', required=True, type=Path)
    parser.add_argument('--onderdeel', choices=('auto', 'papier', 'cd'), default='auto')
    parser.add_argument('--marge-mm', type=float, default=.5)
    parser.add_argument('--dpi', type=float)
    args = parser.parse_args()
    if not np.isfinite(args.marge_mm) or args.marge_mm < 0:
        parser.error('--marge-mm moet een eindig, niet-negatief getal zijn')
    if args.dpi is not None and (not np.isfinite(args.dpi) or args.dpi <= 0):
        parser.error('--dpi moet positief en eindig zijn')

    args.uitvoer.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in args.scans:
        try:
            dpi = args.dpi if args.dpi is not None else read_dpi(path)
            scan = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if scan is None or scan.ndim != 3 or scan.shape[2] != 3 or scan.dtype not in (np.uint8, np.uint16):
                raise ValueError('Een leesbare 8- of 16-bits RGB-scan is vereist')
            image, kind = cut(scan, dpi, args.marge_mm, args.onderdeel)
            dest = args.uitvoer / f'{path.stem}-jewelcase-{kind}.png'
            ok, png = cv.imencode('.png', image)
            if not ok:
                raise OSError('PNG kon niet worden opgeslagen')
            # Store DPI while preserving native 8- or 16-bit pixel values.
            density = round(dpi / .0254)
            chunk = b'pHYs' + struct.pack('>IIB', density, density, 1)
            data = memoryview(png)
            with dest.open('wb') as output:
                output.write(data[:33])
                output.write(struct.pack('>I', 9) + chunk + struct.pack('>I', zlib.crc32(chunk)))
                output.write(data[33:])
            print(f'{dest.name}  {image.shape[1]} × {image.shape[0]} px')
        except (ValueError, OSError, cv.error, IndexError, np.linalg.LinAlgError) as error:
            print(f'{path.name}: {error}', file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
