"""Identify loose, disc-sized round paper on coloured scanner backing."""
import cv2
import numpy as np

from scan_loose_maxi import paper_seed


def compact_scan(width_mm, height_mm):
    return 102 <= min(width_mm, height_mm) <= max(width_mm, height_mm) <= 165 and abs(width_mm - height_mm) <= 15


def round_print_outline(image, ppm):
    """Require a complete round outline and a centre unlike the outer backing."""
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
    # Compare centre colour with the outside backing. This does not tell
    # whether a differently coloured surface shows through an opening.
    half = max(3, round(2 * ppm))
    xp, yp = round(x), round(y)
    center = image[yp-half:yp+half, xp-half:xp+half]
    corners = [image[r:r+2*half, c:c+2*half]
               for r in (0, height-2*half) for c in (0, width-2*half)]
    chroma = lambda patch: np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 1:], axis=(0, 1))
    if min(np.linalg.norm(chroma(center) - chroma(corner)) for corner in corners) < 9:
        return None
    return x, y, radius


def round_print_opening(image, outline, ppm):
    """Measure an opening from its one-sided scanner shadow on pale paper."""
    from scan_cd_facts import wall_circle

    x, y, _ = outline
    wall = wall_circle(image, x, y, 7.5 * ppm, ppm)
    if wall is None:
        return None
    x, y, radius = wall
    angles = np.arange(360) * (2 * np.pi / 360)
    offsets = np.linspace(-.8, .8, 65)
    radii = radius + offsets * ppm
    # Read the raw pixels on either side of the fitted lip. A cast shadow
    # falls inside the opening and recovers sharply at the paper wall.
    xs = (x + np.outer(np.cos(angles), radii)).astype(np.float32)
    ys = (y + np.outer(np.sin(angles), radii)).astype(np.float32)
    sampled = cv2.remap(image, xs, ys, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(sampled, cv2.COLOR_BGR2GRAY).astype(np.float32)
    profiles = np.median(gray.reshape(12, 30, -1), axis=1)
    smooth = cv2.GaussianBlur(profiles, (9, 1), 1.5)
    inside = np.median(smooth[:, offsets < -.55], axis=1)
    paper = np.median(smooth[:, offsets > .55], axis=1)
    wall_band = (offsets >= -.23) & (offsets <= .16)
    depth = np.minimum(inside, paper) - smooth[:, wall_band].min(axis=1)
    gradient = np.gradient(smooth, axis=1)
    near_wall = np.abs(offsets) <= .30
    wall_gradient = gradient[:, near_wall]
    rising = wall_gradient.max(axis=1)
    supported = (depth >= 14) & (rising >= 2.5) & (abs(inside - paper) <= 16) & (paper >= 215)
    # A printed ring can fit a circle too. Require a continuous lit arc with
    # a sharp exit from the shadow, and little or no trough opposite it.
    arc = np.ones(12, dtype=bool)
    for step in range(4):
        arc &= np.roll(supported, -step)
    if not any((depth[(start + np.arange(6, 10)) % 12] < 8).sum() >= 3 for start in np.flatnonzero(arc)):
        return None
    if np.count_nonzero(supported & (rising >= 1.18 * -gradient.min(axis=1))) < 3:
        return None
    observed_wall = np.median(offsets[near_wall][wall_gradient.argmax(axis=1)[supported]])
    return x, y, radius + (observed_wall + .12) * ppm
