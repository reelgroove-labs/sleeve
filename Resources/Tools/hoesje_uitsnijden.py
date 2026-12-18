"""Snijd papieren cd-hoesjes uit TIFF-scans met OpenCV."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np


def fit_edge(evidence, start, stop, lo, hi, slopes, anchor):
    positions = np.arange(start, stop, 2)
    offsets = np.arange(lo, hi + 1)
    slopes = np.asarray(slopes)
    samples = np.rint(
        offsets[None, :, None] + slopes[:, None, None] * (positions - anchor)
    ).astype(int)
    samples = samples.clip(0, evidence.shape[1] - 1)
    strength = evidence[positions[None, None, :], samples]
    # Cap the contribution of strong printed lines and isolated blemishes.
    scores = np.minimum(strength, 16).mean(axis=2)
    slope, offset = np.unravel_index(scores.argmax(), scores.shape)
    return slopes[slope], offsets[offset], scores[slope, offset]


def white_maxi_outline(gray, rect):
    """Fit the four straight edges and the two steps of a portrait maxi card."""
    x, y, w, h = rect
    if not .65 < w/h < .90:
        raise ValueError("Geen duidelijk rechtopstaand maxi-front gevonden op wit")
    smooth = cv.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    gx = np.abs(cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=3) / 8)
    gy = np.abs(cv.Sobel(smooth, cv.CV_32F, 0, 1, ksize=3) / 8)
    sy, sx = round(y + .45*h), x + w//2
    slopes = np.linspace(-.035, .035, 29)
    y1, y2 = round(y + .12*h), round(y + .68*h)
    x1, x2 = round(x + .12*w), round(x + .88*w)
    left = fit_edge(gx, y1, y2, x-7, x+19, slopes, sy)
    right = fit_edge(gx, y1, y2, x+w-30, x+w+5, slopes, sy)
    top = fit_edge(gy.T, x1, x2, y-6, y+15, slopes, sx)
    bottom_slopes = np.linspace(top[0]-.008, top[0]+.008, 13)
    bottom = fit_edge(gy.T, x1, x2, y+h-5, y+h+12, bottom_slopes, sx)
    if min(line[2] for line in (left, right, top)) < 5 or bottom[2] < 1:
        raise ValueError("Schaduw langs de vier papierranden is te zwak")

    def fit_spine(line, direction):
        slope, offset, _ = line
        lo, hi = sorted((offset+4*direction, offset+17*direction))
        spine = fit_edge(gx, round(y+.79*h), round(y+.97*h), lo, hi, [slope], sy)
        positions = np.arange(round(y+.66*h), round(y+.89*h))
        main_x = np.rint(offset + slope*(positions-sy)).astype(int)
        spine_x = np.rint(spine[1] + slope*(positions-sy)).astype(int)
        xx = np.arange(-1, 2)
        main = gx[positions[:,None], main_x[:,None] + xx].max(axis=1).clip(0,16)
        narrowed = gx[positions[:,None], spine_x[:,None] + xx].max(axis=1).clip(0,16)
        scores = np.cumsum(main-narrowed)
        step = positions[int(np.argmax(scores))]
        if spine[2] < 5 or step < y+.70*h or step > y+.83*h:
            raise ValueError("Inkeping onvoldoende zichtbaar op witte achtergrond")
        return spine, step

    left_spine, left_step = fit_spine(left, 1)
    right_spine, right_step = fit_spine(right, -1)
    if abs(left_step-right_step) > .035*h:
        raise ValueError("De twee inkepingen liggen niet op dezelfde hoogte")

    def side_at(line, row):
        return line[1] + line[0]*(row-sy), row

    def corner(side, edge):
        k, x0, _ = side
        m, y0, _ = edge
        row = (y0 + m*(x0-k*sy-sx))/(1-m*k)
        return side_at(side, row)

    bevel = round(.015*w)
    return np.rint([
        corner(left,top), corner(right,top),
        side_at(right,right_step-bevel//2),
        side_at(right_spine,right_step+bevel//2),
        corner(right_spine,bottom), corner(left_spine,bottom),
        side_at(left_spine,left_step+bevel//2),
        side_at(left,left_step-bevel//2),
    ]).astype(np.int32)


def detect_outline(preview, fold=None, white_maxi=False, *, compact_coloured=False):
    height, width = preview.shape[:2]
    # Ignore the scanner border. A sleeve touching this region needs review.
    margin = max(3, round(min(height, width) * (.008 if compact_coloured else .035)))
    inner = preview[margin:-margin, margin:-margin]
    b, g, r = np.moveaxis(inner.astype(np.int16), 2, 0)
    purple = (r - g > 2) & (b - r > 8)
    gray = cv.cvtColor(inner, cv.COLOR_BGR2GRAY)
    keep = np.ones(gray.shape, np.uint8)
    if fold is not None:
        points = np.float32(fold) * (width - 1, height - 1) - margin
        (x1, y1), (x2, y2) = points
        if x1 >= x2:
            raise ValueError("Geef de vouwlijn van links naar rechts op")
        xx = np.arange(gray.shape[1])
        edge = y1 + (xx - x1) * (y2 - y1) / (x2 - x1)
        keep[:] = np.arange(gray.shape[0])[:, None] <= edge

    if compact_coloured or purple.mean() > .27:
        foreground = (~purple).astype(np.uint8) & keep
        border = np.zeros_like(foreground)
        border[[0, -1]] = 1
        border[:, [0, -1]] = 1
        count, labels = cv.connectedComponents(foreground)
        if count < 2:
            raise ValueError("Geen papiercontour gevonden")
        touches_border = np.unique(labels[border != 0])
        foreground[np.isin(labels, touches_border)] = 0
    else:
        # On a white backing the paper edge is usually a thin scanner shadow.
        # Join short gaps without filling the factory-cut corner notches.
        reference = np.percentile(gray, 80)
        deviation = cv.absdiff(gray, np.full_like(gray, round(reference)))
        shadow = (deviation > 11).astype(np.uint8)
        edges = cv.Canny(cv.GaussianBlur(gray, (3, 3), 0), 12, 38)
        foreground = cv.bitwise_or(shadow, edges // 255) & keep

    foreground = cv.morphologyEx(foreground, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv.findContours(foreground, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Geen gesloten papiercontour gevonden")
    contour = max(contours, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(contour)
    if cv.contourArea(contour) < height * width * .07:
        raise ValueError("Papiercontour is te klein of onderbroken")
    if min(x, y, inner.shape[1] - x - w, inner.shape[0] - y - h) <= 2:
        raise ValueError("Papier loopt tot aan de scanrand")
    if cv.contourArea(contour) / (w*h) < .82:
        raise ValueError("Buitenrand is onvoldoende gesloten")
    if white_maxi and purple.mean() <= .27 and fold is None:
        return white_maxi_outline(gray, (x, y, w, h)) + margin
    if cv.contourArea(contour) / cv.contourArea(cv.convexHull(contour)) < .97:
        raise ValueError("Buitenlijn bevat grote onderbrekingen; controleer de scan of geef een contour op")
    return cv.approxPolyDP(contour, 1.4, True).reshape(-1, 2) + margin


def maxi_front_rotation(mask):
    """Put the narrowed spine end on the left of a portrait scan."""
    h, w = mask.shape
    if w >= h:
        raise ValueError("Verwacht een staande scan voor --maxi-front")
    row_widths = np.count_nonzero(mask > 127, axis=1)
    first = np.median(row_widths[round(h*.05):round(h*.18)])
    last = np.median(row_widths[round(h*.82):round(h*.95)])
    if abs(first-last) < w*.008:
        raise ValueError("Kan de kant van de rugstrook niet bepalen")
    return 270 if first < last else 90


def trim_maxi_edges(image, side, *, return_transform=False, ignore_edge_gaps=False):
    """Square the photographed card and preserve only its two die-cut notches."""
    if side not in ("links", "rechts"):
        raise ValueError("Kies links of rechts voor de maxi-inkepingen")
    height, width = image.shape[:2]
    maximum = np.iinfo(image.dtype).max
    opaque = image[:, :, 3] >= maximum // 2

    def inside_line(mask, flip=False, parallel=None):
        if flip:
            mask = mask[::-1]
        rows = np.argmax(mask, axis=0)
        positions = np.arange(mask.shape[1])
        central = ((positions > mask.shape[1] * .30) &
                   (positions < mask.shape[1] * .70) & mask.any(axis=0))
        points = np.column_stack((positions[central], rows[central])).astype(np.float32)
        vx, vy, px, py = cv.fitLine(points, cv.DIST_HUBER, 0, .01, .01).ravel()
        slope = vy / vx
        intercept = py - slope * px
        # Bias the cut very slightly into the stock, beyond small variations
        # along the straight edge and the interpolation at the alpha boundary.
        residual = points[:, 1] - (points[:, 0] * slope + intercept)
        if ignore_edge_gaps:
            # A local gap in dark print can push the whole edge inward.
            # Only use the dominant continuous line to set the inset.
            limit = max(3, .003 * mask.shape[0])
            keep = abs(residual - np.median(residual)) <= limit
            if keep.mean() < .60 and parallel is not None:
                # Missing mask pixels move an edge inward. Use the opposite
                # edge's slope to find the outer supported run on this side.
                levels = points[:, 1] + parallel * points[:, 0]
                keep = abs(levels - np.quantile(levels, .30)) <= limit
            if keep.mean() < .45 or np.ptp(points[keep, 0]) < .55*np.ptp(points[:, 0]):
                raise ValueError("Rechte papierrand onvoldoende bevestigd")
            vx, vy, px, py = cv.fitLine(points[keep], cv.DIST_HUBER, 0, .01, .01).ravel()
            slope = vy / vx
            intercept = py - slope * px
            residual = points[keep, 1] - (points[keep, 0] * slope + intercept)
        intercept += np.quantile(residual, .98) + 2.5
        return (-slope, mask.shape[0] - 1 - intercept) if flip else (slope, intercept)

    top = inside_line(opaque)
    bottom = inside_line(opaque, True, top[0])
    left = inside_line(opaque.T)
    right = inside_line(opaque.T, True, left[0])

    def intersection(horizontal, vertical):
        a, b = horizontal
        c, d = vertical
        x = (c*b+d)/(1-a*c)
        return x, a*x+b

    corners = np.float32([intersection(top, left), intersection(top, right),
                          intersection(bottom, right), intersection(bottom, left)])
    w = round(np.mean([np.linalg.norm(corners[1]-corners[0]), np.linalg.norm(corners[2]-corners[3])]))
    h = round(np.mean([np.linalg.norm(corners[3]-corners[0]), np.linalg.norm(corners[2]-corners[1])]))
    target = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    transform = cv.getPerspectiveTransform(corners, target)
    trimmed = cv.warpPerspective(image, transform, (w,h))
    alpha = trimmed[:, :, 3]
    x_start, x_stop = (0, round(w*.36)) if side == "links" else (round(w*.64), w)
    allowed = np.zeros((h,w), bool)
    depth = round(h * .09)
    allowed[:depth, x_start:x_stop] = True
    allowed[-depth:, x_start:x_stop] = True

    # Only keep transparent components connected to the expected corners.
    # This excludes stray holes or residual transparency along the straight edges.
    _, labels = cv.connectedComponents(((alpha < maximum) & allowed).astype(np.uint8))
    x_corner = round(w * (.055 if side == "links" else .945))
    top_label, bottom_label = labels[0, x_corner], labels[-1, x_corner]
    if not top_label or not bottom_label or top_label == bottom_label:
        raise ValueError("Beide maxi-inkepingen konden niet worden bevestigd")
    top_notch = labels == top_label
    bottom_notch = labels == bottom_label
    # Measure each notch away from the outer corner. A sliver along a
    # vertical side can otherwise connect to the notch at that corner.
    start, stop = round(w * .018), round(w * .043)
    strip = slice(start, stop) if side == "links" else slice(w-stop, w-start)
    top_depth = round(np.quantile(top_notch[:, strip].sum(axis=0), .90)) + 4
    bottom_depth = round(np.quantile(bottom_notch[:, strip].sum(axis=0), .90)) + 4
    top_notch[top_depth:] = False
    bottom_notch[:-bottom_depth] = False
    alpha[~(top_notch | bottom_notch)] = maximum
    return (trimmed, transform) if return_transform else trimmed


def scan_dpi(path):
    """Read the physical resolution macOS reports for the original scan."""
    try:
        info = subprocess.run(
            ["sips", "-g", "dpiWidth", "-g", "dpiHeight", str(path.resolve())],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Scanresolutie onbekend; geef --dpi op") from error
    values = re.findall(r"dpi(?:Width|Height):\s*([0-9.]+)", info)
    if len(values) != 2 or min(map(float, values)) <= 0:
        raise ValueError("Scanresolutie onbekend; geef --dpi op")
    x, y = map(float, values)
    if abs(x-y) > .5:
        raise ValueError("De scan heeft verschillende dpi-waarden per as; geef --dpi op")
    return (x+y)/2


def inset_edges(image, pixels, *, return_origin=False):
    if not pixels:
        return (image, (0, 0)) if return_origin else image
    alpha = image[:, :, 3]
    diameter = 2*pixels+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
    inset = cv.erode(alpha, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
    x, y, w, h = cv.boundingRect((inset != 0).astype(np.uint8))
    if not w or not h:
        raise ValueError("De ingestelde marge laat geen hoesje over")
    result = image[y:y+h, x:x+w].copy()
    result[:, :, 3] = inset[y:y+h, x:x+w]
    return (result, (x, y)) if return_origin else result


def trim_scan_fringe(image, dpi):
    """Measure narrow, continuous light or dark strips at the cut edges."""
    maximum = np.iinfo(image.dtype).max
    gray = cv.cvtColor(image, cv.COLOR_BGRA2GRAY).astype(np.float32) * (255/maximum)
    opacity = image[:, :, 3] == maximum
    limit = max(3, round(.5*dpi/25.4))
    block = max(16, round(1.35*dpi/25.4))
    stride = block//2

    def depth_at_edge(values, opaque):
        detected = []
        for x in range(0, values.shape[1]-block+1, stride):
            patch = values[:2*limit, x:x+block]
            if not opaque[:2*limit, x:x+block].all():
                detected.append((0, 0))
                continue
            profile = np.median(patch, axis=1)
            inside = np.median(profile[limit:2*limit])
            offset = inside-profile[0]
            dark = offset > 20 and np.mean(patch[0] < inside-12) > .80
            light = offset < -8 and np.mean(patch[0] >= 248) > .80
            # A bright scan sliver may be only one or two antialiased
            # rows, so compare it directly with the print just inside.
            near = patch[max(2, round(limit/4)):max(4, round(limit/2))]
            pale_sliver = profile[0] >= 235 and np.mean(
                patch[0] - np.median(near, axis=0) > 40
            ) > .80
            if pale_sliver:
                edge = np.flatnonzero(profile[1:limit] < profile[0]*.72)
                if len(edge):
                    detected.append((-1, int(edge[0])+1))
                    continue
            if not (dark or light):
                detected.append((0, 0))
                continue
            levels = profile[:limit]
            transition = np.flatnonzero(levels > inside-6 if dark else levels < inside+4)
            depth = int(transition[0]) if len(transition) else 0
            gradient = np.diff(profile[:depth+2]) * (1 if dark else -1)
            if depth and gradient.max() >= (6 if dark else 2):
                detected.append((1 if dark else -1, depth))
            else:
                detected.append((0, 0))
        repeated = []
        for a, b, c in zip(detected, detected[1:], detected[2:]):
            if a[0] and a[0] == b[0] == c[0]:
                depths = (a[1], b[1], c[1])
                if max(depths)-min(depths) <= max(2, round(limit/4)):
                    repeated.extend(depths)
        if not repeated:
            return 0
        return min(limit, round(np.quantile(repeated, .9)) + max(1, round(dpi/300)))

    top = depth_at_edge(gray, opacity)
    bottom = depth_at_edge(gray[::-1], opacity[::-1])
    left = depth_at_edge(gray.T, opacity.T)
    right = depth_at_edge(gray.T[::-1], opacity.T[::-1])
    h, w = image.shape[:2]
    return image[top:h-bottom, left:w-right].copy(), (top, right, bottom, left)


def crop_cover(scan, dpi, margin=.5, maxi_front=False, guide=None, *, source_geometry=False):
    """Return the original pixel-depth cut and its inspection image."""
    guide = dict({"maxi_inkepingen": "links"} if maxi_front else {}, **(guide or {}))
    fringe = (0,0,0,0)
    maximum = np.iinfo(scan.dtype).max
    height, width = scan.shape[:2]
    scale = min(1, 1280 / max(height, width))
    preview = cv.resize(scan, (round(width*scale), round(height*scale)), interpolation=cv.INTER_AREA)
    preview = np.rint(preview.astype(np.float32) * (255/maximum)).astype(np.uint8)
    if "contour" in guide:
        outline = np.rint(np.float32(guide["contour"]) * (preview.shape[1]-1, preview.shape[0]-1)).astype(np.int32)
    else:
        try:
            outline = detect_outline(preview, guide.get("vouw"), guide.get("maxi_inkepingen") == "links")
        except ValueError:
            # With only a small border around the scan, the scanner-border
            # exclusion can itself touch the paper. Keep the same contour
            # checks and require observed coloured backing for a closer look.
            if not maxi_front:
                raise
            b, g, r = np.moveaxis(preview.astype(np.int16), 2, 0)
            if np.mean((r - g > 2) & (b - r > 8)) <= .07:
                raise
            outline = detect_outline(preview, guide.get("vouw"), compact_coloured=True)
    if len(outline) < 3 or cv.contourArea(outline.astype(np.float32)) <= 0:
        raise ValueError("Ongeldige contour")

    points = np.float32(outline) * np.float32([width/preview.shape[1], height/preview.shape[0]])
    x, y, w, h = cv.boundingRect(points)
    mask = np.zeros((h, w), np.uint8)
    cv.fillPoly(mask, [np.rint((points - (x,y))*16).astype(np.int32)], 255, cv.LINE_AA, shift=4)
    cut = np.dstack((scan[y:y+h, x:x+w], (mask.astype(np.uint32)*maximum//255).astype(scan.dtype)))
    rotation = guide.get("rotatie")
    if rotation is None:
        rotation = maxi_front_rotation(mask) if maxi_front else 0
    if rotation not in (0, 90, 180, 270):
        raise ValueError("Rotatie moet 0, 90, 180 of 270 graden zijn")
    cut = np.ascontiguousarray(np.rot90(cut, -(rotation // 90)))
    if source_geometry:
        from scan_final_check import quarter_turn_matrix

        to_source = (np.float64([[1, 0, x], [0, 1, y], [0, 0, 1]])
                     @ quarter_turn_matrix(cut.shape, -rotation))
    if "maxi_inkepingen" in guide:
        if source_geometry:
            cut, pose = trim_maxi_edges(cut, guide["maxi_inkepingen"], return_transform=True,
                                       ignore_edge_gaps=guide.get('measured_print_gaps', False))
            to_source = to_source @ np.linalg.inv(pose)
        else:
            cut = trim_maxi_edges(cut, guide["maxi_inkepingen"])
    if margin:
        pixels = round(margin * dpi / 25.4)
        if pixels >= min(cut.shape[:2]) / 2:
            raise ValueError("Snijmarge is te groot voor deze scan")
        cut, (left, top) = inset_edges(cut, pixels, return_origin=True)
        if guide.get("maxi_inkepingen") == "links":
            cut, fringe = trim_scan_fringe(cut, dpi)
        if source_geometry:
            to_source = to_source @ np.float64([[1, 0, left + fringe[3]],
                                                 [0, 1, top + fringe[0]], [0, 0, 1]])
    marked = preview.copy()
    cv.polylines(marked, [outline.astype(np.int32)], True, (65,220,35), 2, cv.LINE_AA)
    if source_geometry:
        return cut, marked, fringe, to_source
    return cut, marked, fringe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uitvoer", required=True, type=Path)
    parser.add_argument("--hulplijnen", type=Path, help="JSON met optionele contour, vouw en rotatie per bestandsnaam")
    parser.add_argument("--marge-mm", type=float, default=.5, help="Snijmarge naar binnen in mm (standaard: 0,5)")
    parser.add_argument("--maxi-front", action="store_true", help="Staande maxi-fronts automatisch uitsnijden met de rugstrook links")
    parser.add_argument("--dpi", type=float, help="Overschrijf de dpi uit de bronscan")
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.marge_mm) or args.marge_mm < 0:
        parser.error("--marge-mm moet nul of positief zijn")
    if args.dpi is not None and (not np.isfinite(args.dpi) or args.dpi <= 0):
        parser.error("--dpi moet positief zijn")
    args.uitvoer.mkdir(parents=True, exist_ok=True)
    guides = json.loads(args.hulplijnen.read_text()) if args.hulplijnen else {}
    failed = False
    for path in args.scans:
        try:
            scan = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if scan is None or scan.ndim != 3 or scan.shape[2] != 3:
                raise ValueError("Een RGB-scan is vereist")
            dpi = args.dpi if args.dpi is not None else (scan_dpi(path) if args.marge_mm else 1)
            cut, marked, fringe = crop_cover(scan, dpi, args.marge_mm, args.maxi_front, guides.get(path.name))
            if any(fringe):
                print(f"{path.name}: extra scanrand boven/rechts/onder/links = {fringe} px")
            if not cv.imwrite(str(args.uitvoer / f"{path.stem}-hoes.png"), cut):
                raise ValueError("Uitsnede kon niet worden opgeslagen")
            if not cv.imwrite(str(args.uitvoer / f"{path.stem}-controle.png"), marked):
                raise ValueError("Controlebeeld kon niet worden opgeslagen")
            print(f"{path.name}: uitsnede en controlebeeld opgeslagen")
        except (ValueError, cv.error) as error:
            print(f"{path.name}: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
