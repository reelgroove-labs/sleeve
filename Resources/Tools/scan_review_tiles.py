"""Read-only native-pixel samples for Final Check."""
import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

SIZE = 288


def features(image, detector):
    factor = min(1., 1600 / max(image.size))
    size = tuple(max(1, round(length * factor)) for length in image.size)
    preview = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.) if size != image.size else image
    gray = np.asarray(preview.convert('L'))
    mask = np.asarray(preview.getchannel('A')) if 'A' in preview.getbands() else None
    points, descriptors = detector.detectAndCompute(gray, mask)
    scale = np.array(image.size) / preview.size
    return np.array([point.pt for point in points], np.float32), descriptors, scale


def registration(left, right):
    a, da, _ = left
    b, db, _ = right
    if da is None or db is None or len(db) < 2:
        return None
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < .72 * n.distance]
    if len(good) < 14:
        return None
    points = a[[m.queryIdx for m in good]]
    target = b[[m.trainIdx for m in good]]
    matrix, mask = cv.estimateAffinePartial2D(points, target, method=cv.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or mask is None:
        return None
    inliers = points[mask.ravel() > 0]
    if len(inliers) < 14 or len(inliers) < .4 * len(good):
        return None
    hull = cv.convexHull(inliers)
    if cv.contourArea(hull) < 1000:
        return None
    return matrix, hull


def positions(width, height, round_part):
    if round_part:
        return [(f'{degrees}°', round(width / 2 + (width / 2 - 1) * math.cos(math.radians(degrees))),
                 round(height / 2 - (height / 2 - 1) * math.sin(math.radians(degrees))))
                for degrees in range(0, 360, 45)]
    return [('Top left', 0, 0), ('Top', width // 2, 0), ('Top right', width - 1, 0),
            ('Left', 0, height // 2), ('Right', width - 1, height // 2),
            ('Bottom left', 0, height - 1), ('Bottom', width // 2, height - 1),
            ('Bottom right', width - 1, height - 1)]


def box(x, y, width, height):
    left = min(max(0, round(x) - SIZE // 2), max(0, width - SIZE))
    top = min(max(0, round(y) - SIZE // 2), max(0, height - SIZE))
    return left, top, min(width, left + SIZE), min(height, top + SIZE)


def seam_tiles(folder, destination, detector):
    try:
        index = json.loads((folder / 'locations.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    outlines = {scan['scan']: np.asarray(scan['corners'], np.float32)
                for scan in index.get('source_outlines', [])}
    tiles = []
    for number, entry in enumerate(index.get('crops', []), 1):
        name = entry.get('image', '')
        if not name or Path(name).name != name or not (folder / name).is_file():
            continue
        with Image.open(folder / name) as image:
            title = f'Seam {number}'
            point = (image.width // 2, image.height // 2)
            observed = entry.get('points', [])
            if observed and 'origin_px' in entry:
                point = tuple(a - b for a, b in zip(observed[0]['pixel'], entry['origin_px']))
            tile = {'title': title, 'output': f'seam-{number}.png', 'seam': True,
                    'note': observed[0].get('reason') if observed else None}
            image.save(destination / tile['output'], icc_profile=image.info.get('icc_profile'))
            names = {scan for observation in observed for scan in observation.get('sources', [])}
            raw_point = np.asarray(observed[0]['pixel'], np.float32) if observed else None
            coordinates = {}
            for scan in names & outlines.keys():
                corners = outlines[scan]
                if raw_point is not None and corners.shape == (4, 2):
                    corners_to_unit = cv.getPerspectiveTransform(corners, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
                    coordinates[scan] = cv.perspectiveTransform(raw_point.reshape(1, 1, 2), corners_to_unit)[0, 0]
            tiles.append((tile, point, features(image, detector), names, coordinates))
    return tiles


def make_tiles(output, sources, destination, round_part, seams=None):
    detector = cv.SIFT_create(nfeatures=3500)
    sources = tuple(dict.fromkeys(sources))
    with Image.open(output) as image:
        reference = features(image, detector)
        preview_size = np.asarray(image.size) / reference[2]
        tiles = []
        for index, (label, x, y) in enumerate(positions(*image.size, round_part)):
            bounds = box(x, y, *image.size)
            tile = {'title': label, 'output': f'output-{index}.png'}
            image.crop(bounds).save(destination / tile['output'], icc_profile=image.info.get('icc_profile'))
            tiles.append((tile, (x, y), reference, set(), {}))
    if seams is not None:
        tiles.extend(seam_tiles(seams, destination, detector))

    candidates = {}
    for path in sources:
        try:
            with Image.open(path) as source:
                match = features(source, detector)
                fits = {}
                for index, (tile, (x, y), sample, names, coordinates) in enumerate(tiles):
                    if names and path.name not in names:
                        continue
                    if path.name in coordinates:
                        u, v = coordinates[path.name] * source.size
                        distance = math.inf
                    else:
                        key = id(sample)
                        if key not in fits:
                            fits[key] = registration(sample, match)
                        if fits[key] is None:
                            continue
                        matrix, hull = fits[key]
                        point = np.array([x, y]) / sample[2]
                        # Avoid extrapolating across a scan from one small matched patch.
                        distance = cv.pointPolygonTest(hull, tuple(point), True)
                        margin = 90
                        if (len(sources) == 1 and sample is reference
                                and cv.contourArea(hull) >= .65 * np.prod(preview_size)):
                            margin = .20 * min(preview_size)
                        if distance < -margin:
                            continue
                        u, v = (matrix @ [*point, 1]) * match[2]
                    if distance <= candidates.get(index, -math.inf):
                        continue
                    if not (0 <= u < source.width and 0 <= v < source.height):
                        continue
                    name = f'source-{index}.png'
                    bounds = box(u, v, *source.size)
                    source.crop(bounds).save(destination / name, icc_profile=source.info.get('icc_profile'))
                    tile.update(source=name, sourceName=path.name,
                                sourcePoint=[round(float(u) - bounds[0], 2), round(float(v) - bounds[1], 2)])
                    candidates[index] = distance
        except (OSError, ValueError, cv.error):
            continue
    return [tile for tile, _, _, _, _ in tiles]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('sources', type=Path, nargs='*')
    parser.add_argument('--round', action='store_true')
    parser.add_argument('--seams', type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    Image.MAX_IMAGE_PIXELS = 250_000_000
    tiles = make_tiles(args.output, args.sources, args.destination, args.round, args.seams)
    (args.destination / 'tiles.json').write_text(json.dumps(tiles), encoding='utf-8')
