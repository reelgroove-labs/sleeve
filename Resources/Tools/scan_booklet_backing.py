"""Last booklet-only review using the coloured sheet behind the page."""
from pathlib import Path

import cv2 as cv
import numpy as np

from scan_booklet_material import tile_key, aligned_band, checked_tile_frame
from scan_paper_border import SIDES, backing_palette
from scan_vinyl_overlap import edge_mappings


def trace(band, valid, pad, ppm, palette=None):
    # Compare chroma locally: the scanner casts a luminance gradient on the backing.
    bgr = band[:, :, :3]
    width = round(.44 * ppm) | 1
    lab = cv.cvtColor(cv.blur(bgr, (width, 3)), cv.COLOR_BGR2LAB).astype(np.float32)
    outer = lab[:round(.65 * ppm)]
    base = np.median(outer, axis=0)
    good = valid.all(axis=0) & (base[:, 0] > 110)
    good &= np.linalg.norm(base[:, 1:] - 128, axis=1) >= 12
    if palette is not None:
        match = np.zeros(len(base), bool)
        for colour in palette:
            match |= np.linalg.norm(base[:, 1:] - colour[1:], axis=1) <= 5
        good &= match
    good &= np.max(np.linalg.norm(outer[:, :, 1:] - base[:, 1:], axis=2), axis=0) <= 6
    delta = np.linalg.norm(lab[:, :, 1:] - base[:, 1:], axis=2)
    distance = pad - (delta > 8).argmax(axis=0)
    good &= (distance > 0) & (distance < 2.5 * ppm)
    good &= delta[pad:pad + round(.22 * ppm)].min(axis=0) > 8
    # An underlying leaf can extend beyond the actual printed face. Require a
    # distinct dark lip and a sustained bright upper sheet immediately at the cut.
    gray = cv.blur(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY), (width, 1))
    inner = np.median(gray[pad:pad + round(.5 * ppm)], axis=0)
    trough = gray[pad - round(.42 * ppm):pad - round(.1 * ppm)].min(axis=0)
    lip = good & (distance > .4 * ppm) & (distance < ppm)
    shoulder = gray[pad - round(.5 * ppm):pad - round(.25 * ppm)].max(axis=0)
    lip &= shoulder.astype(float) - trough > 30
    lip &= (inner > 140) & (trough < inner - 65)
    lip &= gray[pad - round(.10 * ppm):pad + 1].min(axis=0) > inner - 25
    return np.where(good, distance, np.nan), lip, delta


def witness(traces, start, end, ppm, *, require_pair=False):
    """Require agreement throughout a gap, not just at its endpoints."""
    span = slice(start, end + 1)
    if not traces or end < start or end - start > 20 * ppm:
        return None
    d = np.stack([t[0][span] for t in traces])
    if start < 0 or d.shape[1] != end - start + 1:
        return None
    for i, first in enumerate(d):
        for other in d[i + 1:]:
            agrees = (np.abs(first - other) <= .15 * ppm)
            if (agrees & (np.maximum(first, other) <= .4 * ppm)).all():
                return 'booklet cut confirmed just inside the original paper edge'
    if require_pair:
        return None
    for depths, lip in traces:
        if lip[span].mean() >= .95 and np.isfinite(depths[span]).all():
            return 'the raw scan confirms the booklet cut at the upper leaf'
    return None


def straight_gain(distances, assembled, delta, pad, ppm, *, clearance_mm=.23):
    """Find one safe displacement, corroborated along the entire assembled side."""
    if len(distances) < 2 or not np.isfinite(assembled).all():
        return 0
    d = np.stack(distances)
    matches = np.abs(d - assembled) <= .28 * ppm
    # A curled leaf moves between exposures. Require uninterrupted support
    # from at least one tile, and respect the nearer limit of BOTH tiles.
    overlap = np.isfinite(d).sum(axis=0) >= 2
    if (not matches.any(axis=0).all() or overlap.sum() < ppm
            or np.nanmax(np.abs(d - assembled)) > .8 * ppm):
        return 0
    nearest = np.minimum(assembled, np.where(np.isfinite(d), d, np.inf).min(axis=0))
    clearance = max(2, round(clearance_mm * ppm))
    gain = int(nearest.min()) - clearance
    if gain <= 0 or np.max(assembled - gain) > 1.25 * ppm:
        return 0
    if (delta[pad - gain:pad + 1] <= 8).any():
        return 0
    return gain


def preserved_straight_progress(before, after, original, fixed, side, gain, ppm):
    """Keep a source-checked small extension without losing an existing pixel."""
    if not 0 < gain <= .15 * ppm or after.get('reason') or after.get('unmeasured'):
        return False
    turn = SIDES.index(side)
    old, new = np.rot90(original, turn), np.rot90(fixed, turn)
    if (new.shape != (len(old) + gain, *old.shape[1:])
            or not np.array_equal(new[gain:], old) or not np.all(new[:gain, :, 3] == 255)):
        return False
    if any(f.get('kind') != 'missing_paper' for f in after.get('findings', ())):
        return False
    if any(f.get('side') != side and f not in before.get('findings', ())
           for f in after.get('findings', ())):
        return False
    support = after.get('source_samples', {}).get(side, 0)
    if support <= 0 or support < before.get('source_samples', {}).get(side, 0):
        return False
    def loss(review):
        return sum((f['span_px'][1] - f['span_px'][0] + 1) * f.get('depth_mm', 0.)
                   for f in review.get('findings', ()) if f['side'] == side)
    # A newly measured endpoint of the same side can move outwards, even
    # though every old pixel was retained. Keep the renewed DOUBT, too.
    return after.get('status') == 'conflict' and 0 < loss(after) < loss(before)


def improved_cut(before, after, side, ppm):
    """Keep actual progress, including a partial recovery that still needs review."""
    if not after or after.get('reason'):
        return False
    if after['status'] == 'verified':
        return True

    def losses(review, edge=None):
        return sum((f['span_px'][1] - f['span_px'][0] + 1) * f['depth_mm']
                   for f in review['findings'] if (edge is None or f['side'] == edge)
                   and f['kind'] == 'missing_paper')

    def same_region(entry, previous, *, previously_unknown=False):
        # A longer adjacent edge shifts the sample coordinates at its start
        # or extends the last existing finding up to the new corner.
        edge = entry['side']
        old = before.get('side_lengths', {}).get(edge)
        if not old:
            return False
        length = after['side_lengths'][edge]
        shift = length - old if edge == SIDES[(SIDES.index(side) + 1) % 4] else 0
        step = max(1, round(.16 * ppm))
        margin = max(3, round(.13 * ppm)) + step
        for prior in previous:
            if prior['side'] != edge or (not previously_unknown and prior.get('kind') != entry.get('kind')):
                continue
            start, end = prior['span_px']
            left = 0 if start <= margin else start + shift - step
            right = length - 1 if end >= old - 1 - margin else end + shift + step
            if (left <= entry['span_px'][0] and entry['span_px'][1] <= right
                    and (previously_unknown or entry.get('depth_mm', 0) <= prior.get('depth_mm', 0) + 1 / ppm)):
                return True
        return False

    if any(not same_region(gap, before['unmeasured']) for gap in after['unmeasured']):
        return False
    for issue in after['findings']:
        if issue.get('within_tolerance'):
            continue
        if issue['kind'] != 'missing_paper':
            return False
        if same_region(issue, before['findings']):
            continue
        # A newly measurable part of a previously short edge can still be
        # short. Require more source samples there and keep the new warning.
        edge = issue['side']
        prior = before.get('source_samples', {}).get(edge)
        if (not losses(before, edge) or prior is None
                or after.get('source_samples', {}).get(edge, 0) <= prior
                or not same_region(issue, before['unmeasured'], previously_unknown=True)):
            return False
    return losses(after, side) < losses(before, side) and losses(after) < losses(before)


def remaining_raster(image, scans, frames, atlas, side, ppm, audit, evidence):
    """Look for more continuous print after adding the safe rectangular strip."""
    from scan_vinyl_booklet import (audit_booklet_recovery, expanded_booklet_frames,
                                    follows_booklet_shape, restore_raster)
    review, paper, raster = audit
    missing = [f for f in review['findings'] if f['side'] == side and f['kind'] == 'missing_paper']
    if not missing or side not in paper or side not in raster or side not in evidence:
        return None
    turn = SIDES.index(side)
    view = np.rot90(image, turn)
    if not np.all(view[0, :, 3] == 255):
        return None
    columns, ink = raster[side]
    optical = evidence[side]
    if not np.array_equal(columns, paper[side][0]) or not np.array_equal(columns, optical[0]):
        return None
    # A lower leaf or scanner shadow can be farther out than the top page.
    # Require raster in the TIFF and the assembly, bounded by the nearer face.
    face = paper[side][1]
    upper = optical[-1]
    if upper is not None:
        face = np.fmax(face, upper)
    limit = np.maximum(ink, face)
    if not np.any(limit < -.18 * ppm):
        return None
    mapping = np.linalg.inv(atlas[1]) @ edge_mappings(*image.shape[:2])[turn]
    strips = restore_raster(atlas[0], view[:, :, :3], mapping, (columns, limit),
                            np.full_like(limit, np.nan), (), missing, ppm, floor=0)
    cuts = np.zeros(view.shape[1], np.int32)
    for strip, _, _ in strips:
        pad = len(strip)
        depth = (strip[:, :, 3] >= 128).sum(axis=0)
        if not follows_booklet_shape(cuts, pad-depth, pad, None, ppm):
            continue
        if np.any((depth[columns] > 0) & (depth[columns] + face > 0)):
            continue
        expanded = np.concatenate((strip, view))
        fixed = np.ascontiguousarray(np.rot90(expanded, -turn))
        shifted, shifted_atlas = expanded_booklet_frames(frames, atlas, side, pad)
        del expanded
        fresh = {}
        new = audit_booklet_recovery(fixed, scans, shifted, side, ppm, None,
                                     registered_print=True, edge_evidence=fresh)
        if new is not None and improved_cut(review, new[0], side, ppm):
            return fixed, shifted, shifted_atlas, new, fresh, pad
    return None


def review_backing(path, scans, ppm, review, frames, stitch, *, candidate=None, _small_progress=False):
    from scan_paper_border_review import save
    from scan_vinyl_booklet import (audit_booklet_recovery, expanded_booklet_frames,
                                    printed_extension, is_large_sheet)

    findings = review.get('findings', [])
    pending = findings + review.get('unmeasured', [])
    if (review.get('status') not in ('conflict', 'unmeasured') or review.get('reason')
            or not pending or not frames or not 12 <= ppm <= 78 or len(scans) < 2
            or any(f['kind'] != 'missing_paper' for f in findings)):
        return review
    # A proposed straight trim is still in memory. In this mode only
    # corroborate gaps in the new measurement, never repair or save a file.
    if candidate is not None and (findings or review.get('status')!='unmeasured'):
        return review
    image = candidate if candidate is not None else cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or not is_large_sheet(image, ppm):
        return review
    expand = {f['side'] for f in findings}
    if expand and (not stitch or image.shape[2] != 3):
        return review
    turns = {SIDES.index(item['side']) for item in pending}
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask = image[:, :, 3] > 127 if image.shape[2] == 4 else np.ones(gray.shape, bool)
    cuts = {t: np.rot90(mask, t).argmax(axis=0) for t in turns}
    maps = edge_mappings(*gray.shape)
    pad, inside = round(3.8 * ppm), round(1.5 * ppm)
    traces = {t: [] for t in turns}
    for name in dict.fromkeys(scans):
        raw = cv.imread(str(name), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return review
        frame = checked_tile_frame(cv.cvtColor(raw, cv.COLOR_BGR2GRAY), gray, mask,
                                   frames.get(tile_key(name, scans)))
        if frame is None:
            continue
        palette = backing_palette(raw)
        for t in turns:
            band = aligned_band(raw, np.linalg.inv(frame) @ maps[t], pad, inside,
                                len(cuts[t]), cut=cuts[t])
            if band is not None:
                traces[t].append(trace(*band, pad, ppm, palette)[:2])
    confirmed = list(review.get('confirmed_sections', []))
    for item in pending:
        if item['side'] in expand:
            continue
        basis = witness(traces[SIDES.index(item['side'])], *item['span_px'], ppm,
                        require_pair=candidate is not None)
        if not basis:
            return review
        confirmed.append(dict(item, basis=basis))
    if not expand:
        return dict(review, status='verified', confirmed_sections=confirmed, findings=[], unmeasured=[])
    del gray, mask, raw
    atlas = (cv.imread(str(stitch['path']), cv.IMREAD_UNCHANGED), np.asarray(stitch['frame']))
    if atlas[0] is None or atlas[0].ndim != 3 or atlas[0].shape[2] != 4:
        return review
    gains, small_gains = {}, {}
    for t in sorted(turns):
        if SIDES[t] not in expand:
            continue
        mapping = np.linalg.inv(atlas[1]) @ maps[t]
        band = aligned_band(atlas[0], mapping, pad, inside, len(cuts[t]))
        if band is None:
            continue
        d, _, delta = trace(*band, pad, ppm)
        gain = straight_gain([x[0] for x in traces[t]], d, delta, pad, ppm)
        if not gain and _small_progress:
            small = straight_gain([x[0] for x in traces[t]], d, delta, pad, ppm,
                                  clearance_mm=.10)
            if 0 < small <= .15 * ppm:
                small_gains[t] = small
        if gain:
            gains[t] = gain
    if not gains:
        gains = small_gains
    if not gains:
        return review

    result = review
    repairs = list(review.get('repaired', []))
    image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    expanded_sides = []
    for t, gain in gains.items():
        side = SIDES[t]
        if not any(f['side'] == side and f['kind'] == 'missing_paper' for f in result['findings']):
            continue
        view = np.rot90(image, t)
        mapping = np.linalg.inv(atlas[1]) @ edge_mappings(*image.shape[:2])[t]
        # Include the corner shared with the previous extension in this check.
        band = aligned_band(atlas[0], mapping, pad, inside, view.shape[1])
        if band is None:
            continue
        distance, _, delta = trace(*band, pad, ppm)
        if not np.all(distance > gain) or np.any(delta[pad - gain:pad + 1] <= 8):
            continue
        strip = printed_extension(atlas[0], view[:, :, :3], mapping, gain, ppm, backed=True)
        if strip is None:
            continue
        candidate = np.concatenate((cv.cvtColor(strip, cv.COLOR_BGR2BGRA), view))
        fixed = np.ascontiguousarray(np.rot90(candidate, -t))
        del candidate, view
        shifted, shifted_atlas = expanded_booklet_frames(frames, atlas, side, gain)
        # Compare the new pixels against the TIFFs independently of the stitch.
        observed = {}
        measured = audit_booklet_recovery(fixed, scans, shifted, side, ppm, None,
                                          registered_print=True, edge_evidence=observed)
        if measured is None:
            continue
        if not (improved_cut(result, measured[0], side, ppm)
                or (_small_progress and preserved_straight_progress(result, measured[0], image, fixed, side, gain, ppm))):
            continue
        image, frames, atlas, result = fixed, shifted, shifted_atlas, measured[0]
        audit, evidence = measured, observed
        expanded_sides.append(side)
        repairs.append(dict(side=side, kind='printed booklet extension', added_px=gain))
    if not expanded_sides:
        return review

    # Only after the adjoining corners are in place, try a sloping raster
    # edge. A partly transparent extension cannot serve as a rectangular join.
    for side in expanded_sides:
        extra = remaining_raster(image, scans, frames, atlas, side, ppm, audit, evidence)
        if extra is not None:
            image, frames, atlas, audit, evidence, additional = extra
            result = audit[0]
            repairs.append(dict(side=side, kind='printed booklet raster recovered', added_px=additional))
    result.update(repaired=repairs, booklet_source_frames=frames,
                  size_mm=[round(s/ppm, 1) for s in image.shape[1::-1]])
    save(Path(path), image, opaque=True)
    return result


def recover_small_straight_margin(path, scans, ppm, review, frames, stitch):
    """Try the narrow straight recovery only after the existing route is finished."""
    findings = review.get('findings', ())
    if (review.get('status') not in ('conflict', 'unmeasured') or not findings
            or not frames or not stitch or len(set(scans)) < 2 or not 12 <= ppm <= 78
            or any(f['kind'] != 'missing_paper' for f in findings)):
        return review
    from scan_vinyl_booklet import audit_booklet_recovery, is_large_sheet
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or not is_large_sheet(image, ppm):
        return review
    opaque = image if image.shape[2] == 4 else cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    checked = audit_booklet_recovery(opaque, scans, frames, findings[0]['side'], ppm, None,
                                      registered_print=True)
    if checked is None or checked[0].get('reason') or checked[0].get('unmeasured'):
        return review
    renewed = checked[0]
    if (renewed.get('status') != 'conflict' or not renewed.get('findings')
            or any(f['kind'] != 'missing_paper' for f in renewed['findings'])):
        return review
    repaired = review_backing(path, scans, ppm, renewed, frames, stitch, _small_progress=True)
    return repaired if repaired is not renewed and repaired.get('repaired') else review
