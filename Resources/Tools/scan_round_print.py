"""Identify loose, disc-sized round paper on coloured scanner backing."""
import cv2
import numpy as np

from scan_loose_maxi import paper_seed


def compact_scan(width_mm, height_mm):
    return 102 <= min(width_mm, height_mm) <= max(width_mm, height_mm) <= 165 and abs(width_mm - height_mm) <= 15


def round_print_outline(image, ppm):
    """Require a complete round outline and opaque stock across the spindle area."""
    height, width = image.shape[:2]
    if not ppm or not compact_scan(width / ppm, height / ppm):
        return None
    try:
        contour, mixed = paper_seed(image)
    except (ValueError, cv2.error):
        return None
    if mixed or len(contour) < 12:
        return None
    (x, y), (a, b), _ = cv2.fitEllipseDirect(contour)
    radius = (a + b) / 4
    if not (50 <= radius / ppm <= 75 and min(a, b) >= .98 * max(a, b)
            and .98 <= cv2.contourArea(contour) / (np.pi * radius ** 2) <= 1.02):
        return None
    radial = np.linalg.norm(contour[:, 0] - (x, y), axis=1)
    if np.quantile(abs(radial - radius), .98) > .48 * ppm:
        return None
    # A CD opening exposes the scanner backing. Compare colour at the
    # physical centre against backing in all four corners, ignoring shadows.
    half = max(3, round(2 * ppm))
    xp, yp = round(x), round(y)
    center = image[yp-half:yp+half, xp-half:xp+half]
    corners = [image[r:r+2*half, c:c+2*half]
               for r in (0, height-2*half) for c in (0, width-2*half)]
    chroma = lambda patch: np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 1:], axis=(0, 1))
    if min(np.linalg.norm(chroma(center) - chroma(corner)) for corner in corners) < 9:
        return None
    return x, y, radius
