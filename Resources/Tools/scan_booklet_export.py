"""Look through the saved booklet mask, in both directions at every corner."""

import cv2 as cv
import numpy as np

from scan_booklet_material import aligned_band, tile_key
from scan_vinyl_overlap import edge_mappings

SIDES = ('top', 'right', 'bottom', 'left')


def dye(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    violet = (b-r >= 8) & (b-g >= 14) & (g > 100) & (b < 249)
    yellow = (r-b > 30) & (g-b > 23) & (g > 140) & (abs(r-g) < 47)
    return violet | yellow


def strips(im, ppm):
    """Use only the outermost coloured run. A printed inset is not backing."""
    w, h = im.size
    depth = min(round(1.35*ppm), min(w, h)//2)
    if depth < 4:
        return
    for turn, box in enumerate(((0, 0, w, depth), (w-depth, 0, w, h),
                                (0, h-depth, w, h), (0, 0, depth, h))):
        tile = np.rot90(np.asarray(im.crop(box).convert('RGBA')), turn)
        visible = tile[:, :, 3] >= 128
        cut = visible.argmax(axis=0)
        first = visible.any(axis=0) & dye(tile[cut, np.arange(len(cut)), :3])
        # Do not let a single speck seed a cleanup.
        border = np.flatnonzero(np.diff(np.r_[False, first, False]))
        spans = [(lo, hi) for lo, hi in border.reshape(-1, 2) if hi-lo >= .20*ppm]
        if spans:
            yield turn, tile, cut, spans


def source_mask(item, transform, tile, cut, spans, ppm, *, model=None):
    """Every removed sample must join the local backing in both files."""
    depth, width = tile.shape[:2]
    zero = max(4, round(ppm))
    scans = item.get('scans') or []
    frames = item.get('booklet_source_frames') or {}
    proven = np.ones((depth, width), bool)
    observed = np.zeros(width, bool)
    rows = np.arange(depth)[:, None]
    saved = tile[:, :, :3].astype(np.float32)
    for source in dict.fromkeys(scans):
        frame = frames.get(tile_key(source, scans))
        if frame is None:
            continue
        try:
            t = np.linalg.inv(frame) @ transform
        except (ValueError, np.linalg.LinAlgError):
            return None
        raw = cv.imread(str(source), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return None
        if model is not None:
            from scan_booklet_rectify import rectified_band
            sample = rectified_band(raw, frame, transform, zero, depth, width, model)
        else:
            sample = aligned_band(raw, t, zero, depth, width)
        del raw
        if sample is None:
            continue
        band, covered = sample
        rgb = band[:, :, ::-1].astype(np.float32)
        columns = covered.all(0)
        tone = np.median(rgb[:zero//2], axis=0)
        outside = dye(tone) & ((np.linalg.norm(rgb[:zero//2]-tone, axis=2) < 20).mean(0) >= .85)
        same = np.linalg.norm(rgb-tone, axis=2) < 19
        # A small amount of scanner noise in the far background is harmless.
        # From just outside the paper inwards no gaps can be bridged.
        connected = np.logical_and.accumulate(same[zero//2:], axis=0)[zero-zero//2:]
        matches = (np.linalg.norm(saved-tone, axis=2) < 19) & dye(saved)
        matches &= np.linalg.norm(rgb[zero:]-saved, axis=2) < 18
        region = np.logical_and.accumulate(matches | (rows < cut), axis=0)
        region &= outside & connected & (rows >= cut)
        proven[:, columns] &= region[:, columns]
        observed |= columns
    proven &= observed
    # Require a measurable, connected run at the visible cut. Do not square
    # off a rounded corner or bridge two streaks separated by original ink.
    allowed = np.zeros(width, bool)
    for lo, hi in spans:
        allowed[lo:hi] = True
    proven &= allowed
    changes = np.flatnonzero(np.diff(np.r_[False, proven.any(0), False]))
    for lo, hi in changes.reshape(-1, 2):
        section = proven[:, lo:hi]
        corner = lo == 0 or hi == width
        minimum = (.15 if corner else .20)*ppm
        # A soft paper transition may match individual pixels of the
        # backing. Do not punch little isolated notches into a straight edge.
        if (hi-lo < .32*ppm and (hi-lo < minimum or section.sum() < .04*ppm**2)
                or (not corner and hi-lo < 1.5*ppm and section.sum(0).max() == 1)):
            section[:] = False
    return proven


def inspect(im, item, ppm, audit, *, repair=False):
    """Return a warning and optionally a source-confirmed alpha-only repair."""
    model = (item.get('paper_border_audit') or {}).get('rectification')
    if model:
        from scan_booklet_rectify import pixel_hash, verify_rectified_booklet
        pixels = np.asarray(im.convert('RGBA'))
        if (not (pixels[:,:,3] == 255).all()
                or pixel_hash(np.ascontiguousarray(pixels[:,:,:3][:,:,::-1])) != model.get('pixel_hash')):
            return 'The rectified booklet pixels changed after their source check.', None
        checked = verify_rectified_booklet(item.get('path'), item.get('scans') or [], model, ppm)
        audit['rectified_source_check'] = {k: v for k, v in checked.items() if k != 'rectification'}
        if checked['status'] != 'verified':
            return 'Cannot confirm the rectified booklet against every original TIFF.', None
        return None, None
    return inspect_backing(im, item, ppm, audit, repair=repair)


def inspect_backing(im, item, ppm, audit, *, repair=False, model=None):
    """Find backing on every edge, including the sides next to a corrected edge."""
    w, h = im.size
    axes = edge_mappings(h, w)
    corrections = []
    for turn, tile, cut, spans in strips(im, ppm):
        area = source_mask(item, axes[turn], tile, cut, spans, ppm, model=model)
        if area is None:
            return 'Cannot confirm the saved booklet edge against the registered TIFFs.', None
        if not area.any():
            continue
        side = SIDES[turn]
        audit.setdefault('registered_backing_px', {})[side] = int(area.sum())
        if area[-1].any() or area.sum() > .5*ppm*tile.shape[1]:
            return 'Check the '+side+' booklet edge. The background boundary is uncertain.', None
        corrections.append((turn, area))
    if not corrections:
        return None, None
    warning = 'Scanner backing remains at the '+SIDES[corrections[0][0]]+' edge of the booklet.'
    if not repair:
        return warning, None
    result = np.array(im.convert('RGBA'))
    for turn, area in corrections:
        np.rot90(result, turn)[:len(area), :, 3][area] = 0
    return warning, result
