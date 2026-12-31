"""Translate Tesseract line boxes to the format used by Sleeve's OCR readers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2 as cv


ROTATIONS = {
    90: cv.ROTATE_90_CLOCKWISE,
    180: cv.ROTATE_180,
    270: cv.ROTATE_90_COUNTERCLOCKWISE,
}
if __package__:
    from .location import RUNTIME
else:
    from location import RUNTIME


def recognize(source, boxes, *, deadline=None):
    """Run Node directly so a timed out reader cannot leave a worker behind."""
    rows = []
    view = cv.imread(source, cv.IMREAD_COLOR)
    if view is None:
        return None
    scale = min(1., 1800 / max(view.shape[:2]))
    if scale < 1:
        view = cv.resize(view, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    angles = (0,) if boxes else (0, 90, 180, 270)
    with tempfile.TemporaryDirectory() as temp:
        files = []
        for angle in angles:
            rotated = cv.rotate(view, ROTATIONS[angle]) if angle else view
            path = str(Path(temp) / f'{angle}.png')
            if not cv.imwrite(path, rotated):
                return None
            files.append(path)
        command = [str(RUNTIME / 'node'), str(RUNTIME / 'vision-compatible.cjs'), *files]
        try:
            wait = 12 if deadline is None else min(12, deadline - time.monotonic())
            if wait <= 0:
                return None
            result = subprocess.run(command, capture_output=True, text=True, timeout=wait, check=True)
            pages = [json.loads(line) for line in result.stdout.splitlines()]
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f'Tesseract could not read this image: {error}', file=sys.stderr)
            return None
    for angle, page in zip(angles, pages):
        for line in page['lines']:
            label = ' '.join(line['text'].split())
            if not label:
                continue
            confidence = max(0., line['confidence'] / 100)
            if not boxes:
                rows.append(f'{angle}\t{confidence:.3f}\t{label}')
                continue
            box = line['bbox']
            baseline = line['baseline']
            x0, x1, y0, y1 = (box[key] for key in ('x0', 'x1', 'y0', 'y1'))
            rise = baseline['y1'] - baseline['y0']
            left, right = y1 - rise / 2, y1 + rise / 2
            height = y1 - y0
            corners = [(x0, left - height), (x1, right - height), (x1, right), (x0, left)]
            quad = ';'.join(f"{x / page['width']:.6f},{1 - y / page['height']:.6f}" for x, y in corners)
            rows.append(f'{confidence:.3f}\t{label}\t{quad}')
    return ''.join(row+'\n' for row in rows)


def main():
    out = recognize(sys.argv[1], len(sys.argv)>2)
    if out is None:
        return 1
    sys.stdout.write(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
