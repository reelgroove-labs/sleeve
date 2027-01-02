"""Recover a narrow strip of printed paper on a large assembled vinyl insert."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scan_paper_border import SIDES, backing_palette, measure_oriented_side
from scan_paper_border_review import assessment, merge_edge_readings, observations, repaired_depth, runs, save
from scan_vinyl_face import confirms_interval, face_profiles, physical_face
from scan_vinyl_overlap import edge_mappings, native_strip, recover_jacket_overlaps
from scan_booklet_material import (tile_key, tile_sources, aligned_band, checked_tile_frame, confirm_booklet_material,
                                   confirm_registered_booklet_sections, corner_matte, material_band, measure_booklet,
                                   merge_readings)
from scan_booklet_native import (limit_white_booklet_extension, render_booklet_confirmed_line, render_booklet_raster_rail,
                                 refine_registered_booklet_line, render_native_extension, render_registered_booklet_line,
                                 render_lit_booklet_tail, render_stitched_booklet_extension, render_white_overlap_rail,
                                 straight_booklet_trim)
from scan_booklet_raster import raster_band, raster_entries, raster_outline
from scan_booklet_edges import booklet_edge_exposure, scanner_paper_edge
from scan_booklet_shadow import overlap_inside_depth, replace_shadowed_booklet_strip


CONFIRMED_BOOKLET_EDGE = 'straight booklet edge confirmed in the original partial scans'


def is_large_sheet(image, ppm):
    return (5 <= ppm <= 78 and image is not None and image.ndim == 3
            and image.dtype == np.uint8 and image.shape[2] in (3, 4)
            and min(image.shape[:2]) >= 220 * ppm
            and max(image.shape[:2]) <= 1.16 * min(image.shape[:2]))


def booklet_source_frames(raw_path, scans, raw_to_final):
    metadata = json.loads(Path(str(raw_path)+'.scans.json').read_text())
    frames = {}
    for name, (path, tile) in tile_sources(scans, metadata).items():
        with Image.open(path) as raw:
            w,h = raw.size
        start = np.float32(((0,0),(w,0),(w,h),(0,h)))
        matrix = cv.getPerspectiveTransform(start,np.float32(tile['corners']))
        frames[name] = (raw_to_final @ matrix).tolist()
    return frames


def source_faces(image, scans, metadata, final_to_stitch, ppm, *, backing=None, raster=None, palettes=None):
    height, width = image.shape[:2]
    lengths = (width, height, width, height)
    mappings = edge_mappings(height, width)
    outside = round(2.6 * ppm)
    inside = round(1.05 * ppm)
    columns = [np.arange(3, length - 3, max(1, round(.16 * ppm))) for length in lengths]
    peaks = {}
    material = [[] for _ in lengths]
    for path, tile in tile_sources(scans, metadata).values():
        raw = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        h, w = raw.shape[:2]
        to_source = cv.getPerspectiveTransform(np.float32(tile['corners']),
                                               np.float32(((0, 0), (w, 0), (w, h), (0, h))))
        palette = backing_palette(raw)
        if palettes is not None and len(palette):
            palettes.append(palette)
        for side, (matrix, length) in enumerate(zip(mappings, lengths)):
            mapping = to_source @ final_to_stitch @ matrix
            samples = aligned_band(raw, mapping, outside, inside, length)
            if samples is None:
                continue
            band, covered = samples
            if backing is not None:
                material[side].append(material_band(band, covered, palette, outside, ppm))
            if raster is not None:
                raster_columns, depth = raster_entries(band, covered, outside, ppm)
                if side in raster:
                    depth = np.fmax(raster[side][1], depth)
                raster[side] = raster_columns, depth
            complete = covered.all(axis=0)
            if not complete.any():
                continue
            strengths, offsets = face_profiles(band, complete, outside, ppm, columns[side])
            if side in peaks:
                np.maximum(peaks[side][0], strengths, out=peaks[side][0])
            else:
                peaks[side] = (strengths, offsets)
    if backing is not None:
        backing.update({side: merge_readings(rows) for side, rows in enumerate(material) if rows})
    return {side: physical_face(*profile, columns[side], lengths[side], ppm)
            for side, profile in peaks.items()}


def safe_extension(line, length, ppm):
    if line is None:
        return 0
    columns, offsets, valid, *_ = line
    # Keep one straight cut. Require support near both corners and through
    # the whole side, and leave room for the narrow shadow and paper fibres.
    if valid.mean() < .80:
        return 0
    observed = columns[valid]
    if (observed[0] > .65 * ppm or length - 1 - observed[-1] > .65 * ppm
            or np.max(np.diff(observed), initial=0) > 3. * ppm):
        return 0
    limits = []
    divisions = np.linspace(0, length, 9)
    for start, stop in zip(divisions[:-1], divisions[1:]):
        section = (columns >= start) & (columns < stop)
        present = section & valid
        if present.sum() < .68 * section.sum():
            return 0
        limits.append(np.quantile(-offsets[present], .12))
    amount = int(np.floor(min(min(limits) - .12 * ppm, .50 * ppm)))
    return amount if amount >= max(2, round(.085 * ppm)) else 0


def backed_extension(measurement, length, ppm):
    """Keep well inside an independent trace of the scanner-to-paper edge."""
    columns, _, _, offsets, _ = measurement
    valid = np.isfinite(offsets)
    if valid.mean() < .80:
        return 0
    xs = columns[valid]
    if xs[0] > .85 * ppm or length - 1 - xs[-1] > .85 * ppm or np.diff(xs).max(initial=0) > 12. * ppm:
        return 0
    clearance = []
    for section in np.array_split(np.arange(len(columns)), 8):
        supported = valid[section]
        if supported.mean() < .50:
            return 0
        clearance.append(np.quantile(-offsets[section][supported], .06))
    amount = int(np.floor(min(min(clearance) - .21 * ppm, .95 * ppm)))
    return amount if amount >= round(.22 * ppm) else 0


def crossing_dark_ink(pixels, amount, ppm):
    light = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY)
    pale = cv.dilate(light, np.ones((3, max(5, round(1.7 * ppm))), np.uint8))
    dark = (pale >= 184) & (pale.astype(np.int16) - light >= 47)
    rows = max(2, round(.10 * ppm))
    # Look for the same dark strokes on both sides of the original cut.
    # A uniformly dark or unscanned strip cannot satisfy this test.
    crosses = dark[amount-rows:amount+rows].all(axis=0)
    return crosses.sum() >= max(4, round(.26 * ppm))


def printed_extension(stitch, image, mapping, amount, ppm, *, backed=False):
    length = image.shape[1]
    depth = round(.85 * ppm)
    sampled = native_strip(stitch, mapping, depth, length, amount)
    if sampled is None:
        return None
    band, visible = sampled
    if not visible.all() or (band[:, :, 3] < 250).any():
        return None
    pixels = band[:, :, :3]
    existing = image[:depth]
    delta = cv.absdiff(pixels[amount:], existing)
    # Only use the very same stitched image and rendering geometry. A
    # colour or orientation change in the original export vetoes recovery.
    correction = None
    if np.quantile(delta, .95) > 8 or np.quantile(delta, .995) > 24:
        if not backed:
            return None
        # Match the local lighting correction already used on this exact
        # stitched strip. Apply it only to the newly included pixels.
        difference = existing.astype(np.float32)-pixels[amount:]
        correction = cv.GaussianBlur(np.median(difference, axis=0)[None], (0,0), max(1.,.50*ppm))[0]
        residual = np.abs(difference-correction)
        if np.max(abs(correction)) > 24 or np.quantile(residual,.95) > 6 or np.quantile(residual,.995) > 18:
            return None
    light = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY).astype(np.float32)
    residual = cv.absdiff(light, cv.GaussianBlur(light, (0, 0), max(.8, .075 * ppm)))
    # The correction is for printed artwork lost at the cut. Leave blank
    # paper margins at their existing size.
    printed = residual[:amount].mean(axis=0) >= 5.
    density = .16 if backed else .40
    textured = any(group.mean() >= density for group in np.array_split(printed, 12))
    if not textured and not (backed and crossing_dark_ink(pixels, amount, ppm)):
        return None
    if correction is None:
        return pixels[:amount]
    return np.uint8(np.rint(np.clip(pixels[:amount]+correction, 0, 255)))


def restore_raster(stitch, view, mapping, raw_raster, raw_backing, palette, losses, ppm, *, floor):
    columns, raw_trace = raw_raster
    depth = round(1.05 * ppm)
    outside = round(2.6 * ppm)
    length = view.shape[1]
    sample = aligned_band(stitch, mapping, outside, depth, length)
    if sample is None:
        return None
    band, valid = sample
    _, joined_trace = raster_entries(band[:, :, :3], valid, outside, ppm)
    # Registration to the assembled image is not enough on its own: both
    # the assembly and a TIFF must show the same transition into print.
    agrees = abs(joined_trace-raw_trace) <= .55 * ppm
    trace = np.where(agrees, np.maximum(joined_trace, raw_trace), np.nan)
    if np.isfinite(raw_backing).any() and len(palette):
        # A run of pale or solid ink can interrupt raster measurements.
        # The same explicitly measured coloured backdrop in the TIFF and
        # in the assembly can support that section of a single cut.
        _, _, _, joined_backing, _ = material_band(band[:, :, :3],valid,palette,outside,ppm)
        backed = abs(joined_backing-raw_backing) <= .40 * ppm
        from_backing = np.maximum(joined_backing,raw_backing) + .28 * ppm
        from_backing = np.fmax(np.fmax(from_backing,raw_trace),joined_trace)
        trace = np.where(~agrees & backed,from_backing,trace)
    supported = valid[:outside] & (band[:outside, :, 3] >= 250)
    reach = np.cumprod(supported[::-1],axis=0).sum(axis=0).astype(np.float32)
    available = cv.erode(reach[None], np.ones((1,max(3,round(.55*ppm)|1)),np.uint8))[0]
    previous_outline = None
    for taper, follow_edge in ((True,True),(True,False),(False,False)):
        outline = raster_outline(columns, trace, length, ppm, floor=floor, allow_taper=taper, follow_edge=follow_edge)
        # Try the straight cut too if a longer repair fails. Missing
        # assembly pixels never turn either option into a stepped outline.
        if outline is None or np.array_equal(outline,previous_outline) or np.any(available < outline):
            continue
        previous_outline = outline
        meaningful = round(4*ppm)
        touches_loss = False
        for finding in losses:
            a,b = finding['span_px']
            ink = agrees & (columns >= a) & (columns <= b)
            gained = outline[a:b+1] >= floor + .10 * ppm
            if ink.sum() >= 3 and (gained.mean() >= .65 or any(stop-start >= meaningful for start,stop in runs(gained))):
                touches_loss = True
                break
        if not touches_loss:
            continue
        restored = raster_band(band, valid, view[:depth], outline, ppm)
        if restored is not None:
            yield restored, float(np.median(outline)) / ppm, float(np.mean(outline)) / ppm


def recheck_raster(image, scans, old_audit, side, new_extent, ppm):
    fixed = image if image.shape[2] == 4 else cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    cv.setRNGSeed(1)
    measured, _ = observations(fixed, scans, ppm)
    if measured is None:
        return None
    old_backing = {entry['turn'] for entry in old_audit['findings'] if entry['kind'] == 'retained_backing'}

    def backing_on_new_edge(edges):
        return [entry for entry in assessment(edges,ppm)['findings'] if entry['kind'] == 'retained_backing'
                and (entry['turn'] == side or entry['turn'] not in old_backing)]

    retained = backing_on_new_edge(measured)
    if not retained:
        return image
    # A newly extended side can meet a rounded corner. Follow that corner
    # only in the added strip, protecting every earlier pixel.
    adjusted = fixed.copy()
    new_paper = np.zeros(fixed.shape[:2], np.bool_)
    np.rot90(new_paper,side)[:new_extent] = True
    for finding in retained:
        turn = finding['turn']
        a,b = finding['span_px']
        edge = measured[turn]
        if turn not in ((side+1)%4,(side-1)%4) or b-a > 1.15 * ppm:
            return None
        left, right = max(0,a-round(.62*ppm)), min(len(edge.depth),b+round(.62*ppm)+1)
        shape = repaired_depth(edge,[finding],ppm)[left:right]
        depth = min(int(np.ceil(shape.max()))+2,round(1.05*ppm))
        target = np.rot90(adjusted,turn)[:depth,left:right,3]
        allowed = np.rot90(new_paper,turn)[:depth,left:right]
        matte = np.rint(255*np.clip(np.arange(depth)[:,None]-shape+.75,0,1)).astype(np.uint8)
        np.minimum(target,matte,out=target,where=allowed)
    if np.array_equal(adjusted,fixed):
        return None
    cv.setRNGSeed(1)
    final_edges, _ = observations(adjusted,scans,ppm)
    return adjusted if final_edges is not None and not backing_on_new_edge(final_edges) else None


def recover_booklet_edge(image, raw_path, scans, raw_to_final, dpi):
    """Keep the original image, adding only pixels from its own stitched source."""
    ppm = float(dpi or 0.) / 25.4
    if not is_large_sheet(image, ppm) or image.shape[2] != 3 or len(scans) < 2:
        return image, None
    metadata = json.loads(Path(str(raw_path) + '.scans.json').read_text())
    reverse = np.linalg.inv(raw_to_final)
    backing = {}
    raster = {}
    palettes = []
    faces = source_faces(image, scans, metadata, reverse, ppm, backing=backing, raster=raster, palettes=palettes)
    palette = np.unique(np.concatenate(palettes),axis=0) if palettes else np.empty((0,3))
    h, w = image.shape[:2]
    lengths = (w, h, w, h)
    ranked = [(safe_extension(line, lengths[side], ppm), side, False) for side, line in faces.items()]
    ranked.extend((backed_extension(line, lengths[side], ppm), side, True) for side, line in backing.items())
    ranked.sort(reverse=True)
    raster_sides = [side for side, (_, trace) in raster.items() if np.mean(trace <= -.31 * ppm) >= .24]
    if not raster_sides and (not ranked or not ranked[0][0]):
        return image, None
    stitch = cv.imread(str(raw_path), cv.IMREAD_UNCHANGED)
    if stitch is None or stitch.ndim != 3 or stitch.shape[2] != 4 or stitch.dtype != np.uint8:
        return image, None
    mappings = edge_mappings(h, w)
    cv.setRNGSeed(1)
    observations_before, _ = observations(cv.cvtColor(image, cv.COLOR_BGR2BGRA), scans, ppm)
    if observations_before is None:
        return image, None
    audit = assessment(observations_before, ppm)
    findings = [entry for entry in audit['findings']
                if entry['kind'] == 'missing_paper' and not entry.get('within_tolerance')]
    missing_print_sides = {entry['turn'] for entry in findings}
    original = None
    for amount, side, backed in ranked:
        if not amount:
            break
        if side not in missing_print_sides:
            continue
        view = np.rot90(image, side)
        extension = printed_extension(stitch, view, reverse @ mappings[side], amount, ppm, backed=backed)
        if extension is not None:
            original = side, extension
            break
    restored = []
    for side in missing_print_sides.intersection(raster_sides):
        if original is not None and original[0] != side:
            continue
        losses = [entry for entry in findings if entry['turn'] == side]
        view = np.rot90(image, side)
        floor = len(original[1]) if original is not None else 0
        for strip, median_mm, mean_mm in restore_raster(stitch, view, reverse @ mappings[side], raster[side],
                                                       backing[side][3],palette,losses,ppm,floor=floor):
            if original is not None:
                previous = original[1]
                if (mean_mm - len(previous)/ppm < .065 or len(strip) <= len(previous)
                        or not np.all(strip[-len(previous):,:,3] == 255)):
                    continue
                strip[-len(previous):,:,:3] = previous
            restored.append((mean_mm, median_mm, side, strip))
    for mean_mm, median_mm, side, strip in sorted(restored, key=lambda entry: (entry[0], len(entry[3])),reverse=True):
        view = np.rot90(image, side)
        if (strip[:, :, 3] == 255).all():
            combined = np.concatenate((strip[:, :, :3], view))
        else:
            combined = np.concatenate((strip, cv.cvtColor(view, cv.COLOR_BGR2BGRA)))
        fixed = np.ascontiguousarray(np.rot90(combined, -side))
        earlier_extent = len(original[1]) if original is not None else 0
        checked = recheck_raster(fixed,scans,audit,side,len(strip)-earlier_extent,ppm)
        if checked is not None:
            return checked, dict(side=SIDES[side], pixels=len(strip), mm=round(len(strip)/ppm,3),
                                 median_mm=round(median_mm,3), mean_mm=round(mean_mm,3),
                                 method='printed raster traced in the original TIFFs')
    if original is not None:
        side, extension = original
        fixed = np.ascontiguousarray(np.rot90(np.concatenate((extension, np.rot90(image,side))), -side))
        return fixed, dict(side=SIDES[side], pixels=len(extension), mm=round(len(extension) / ppm, 3))
    return image, None


def corroborate_booklet_audit(audit, faces, ppm):
    """Use a second reading of the source for shallow, previously unmeasured zones."""
    if not audit.get('unmeasured'):
        return audit
    remaining = []
    confirmed = list(audit.get('confirmed_sections', ()))
    for section in audit['unmeasured']:
        measured = confirms_interval(faces.get(section['side']), section, ppm)
        if measured is None or not (-.55 <= measured[0] <= measured[1] <= -.06):
            remaining.append(section)
        else:
            confirmed.append(dict(section, depth_mm=measured, basis=CONFIRMED_BOOKLET_EDGE))
    if len(remaining) == len(audit['unmeasured']):
        return audit
    status = ('conflict' if any(not entry.get('within_tolerance') for entry in audit['findings'])
              else 'unmeasured' if remaining else 'verified')
    return dict(audit, unmeasured=remaining, confirmed_sections=confirmed, status=status)


def measured_booklet_gain(before, after, cut, new_cut, pad, ppm):
    if before is None or after is None or not np.array_equal(before[0],after[0]):
        return False
    columns, first_face = before
    second_face = after[1]
    gained = (cut-new_cut+pad)[columns]
    changed = gained>=.12*ppm
    # The source edge should move relative to the mask by exactly what
    # was restored. The scanner backing must still be outside that mask.
    consistent = (abs(second_face-first_face-gained)<=.17*ppm)
    safe = consistent & (second_face<=.045*ppm) & (first_face<-.26*ppm)
    if np.count_nonzero(changed & (second_face>.13*ppm)) > .015*changed.sum():
        return False
    step = max(1,int(np.median(np.diff(columns)))) if len(columns)>1 else 1
    restored = np.count_nonzero(changed & safe)
    return restored*step>=14.*ppm and restored>=.58*changed.sum()


def follows_booklet_shape(old_cut, new_cut, pad, paper, ppm, *, allow_pending=False):
    eligible = (old_cut<=1.35*ppm) & (new_cut-pad<=1.35*ppm)
    stations = np.flatnonzero(eligible)
    if len(stations)<16:
        return False
    x = stations/max(1,len(old_cut)-1)
    before = old_cut[stations]
    after = new_cut[stations]-pad
    prior_residual = abs(before-np.polyval(np.polyfit(x,before,1),x))
    current_residual = abs(after-np.polyval(np.polyfit(x,after,1),x))
    # A straight output edge must remain straight through tile handoffs.
    # Allow raster rounding, and leave the established cut in place when
    # only a partial strip can be recovered without changing its shape.
    if np.quantile(prior_residual,.98)<=max(1.,.045*ppm):
        return np.quantile(current_residual,.98)<=max(1.05,.055*ppm)
    prior = np.quantile(prior_residual,.90)
    current = np.quantile(current_residual,.90)
    if current<=max(.15*ppm,prior+.065*ppm):
        return True
    if paper is None:
        return allow_pending
    columns,trace = paper
    changed = (old_cut-new_cut+pad)[columns]>=.11*ppm
    retained = np.isfinite(trace) & (trace<=.045*ppm) & (trace>=-.30*ppm)
    # A non-straight cut needs a measured paper edge over the area that
    # changed. Recovery must not create an unsupported bend at a handoff.
    return changed.any() and np.count_nonzero(changed & retained)>=.91*changed.sum()


def booklet_atlas(image, info):
    if not info or not Path(info['path']).is_file():
        return None
    raw = cv.imread(info['path'],cv.IMREAD_UNCHANGED)
    if raw is None or raw.ndim!=3 or raw.shape[2] not in (3,4):
        return None
    gray = cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    mask = image[:,:,3]>=128 if image.shape[2]==4 else np.ones(gray.shape,bool)
    frame = checked_tile_frame(cv.cvtColor(raw[:,:,:3],cv.COLOR_BGR2GRAY),gray,mask,info['frame'])
    return (raw,frame) if frame is not None else None


def inspect_booklet_edges(image, scans, frames, ppm):
    """Recheck the native border strips without warping a whole TIFF for each side."""
    mask = image[:,:,3]>=128
    gray = cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    pad = round(2.6*ppm)
    readings = []
    sides = []
    for turn,direction in enumerate(edge_mappings(*image.shape[:2])):
        viewed = np.rot90(mask,turn)
        depth = viewed.argmax(axis=0)
        visible = viewed.any(axis=0)
        lo = int(depth.min())-pad
        hi = int(depth.max())+pad+1
        if hi-lo>24.*ppm:
            # At the two tips of a sloping side, rays can enter the adjoining
            # side far from the edge being checked. Report those rays as
            # uncovered instead of losing the other edge measurements.
            corner = round(2.6*ppm)
            centre = depth[corner:-corner]
            lo,hi = int(centre.min())-pad,int(centre.max())+pad+1
            if hi-lo>24.*ppm:
                return observations(image,scans,ppm)[0]
            outside = (depth<lo+pad) | (depth>=hi-pad)
            visible &= ~outside
            depth = np.clip(depth,lo+pad,hi-pad-1)
        position = np.array([[1.,0.,pad],[0.,1.,-lo],[0.,0.,1.]])@np.linalg.inv(direction)
        sides.append((depth,visible,lo,(len(depth)+2*pad,hi-lo),position))
    for path in scans:
        raw = cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return observations(image,scans,ppm)[0]
        frame = checked_tile_frame(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,mask,frames.get(tile_key(path, scans)))
        if frame is None:
            return observations(image,scans,ppm)[0]
        source_coverage = np.ones(raw.shape[:2], np.uint8)
        palette = backing_palette(raw)
        edges = []
        for depth,visible,lo,size,position in sides:
            transform = position@frame
            strip = cv.warpPerspective(raw,transform,size,flags=cv.INTER_CUBIC)
            covered = cv.warpPerspective(source_coverage,transform,size,flags=cv.INTER_NEAREST)>0
            edges.append(measure_oriented_side(strip,covered,depth,visible,-lo,pad,ppm,palette))
        readings.append(edges)
    return merge_edge_readings(readings,ppm)


def backed_booklet_strip(view, frame, atlas, face, colour, ppm):
    """Recover a continuous strip where backing and the paper face both bound it."""
    if face is None or colour is None or view.shape[2]!=3:
        return None
    columns, paper = face
    if not np.array_equal(columns,colour[0]):
        return None
    exterior = colour[1]
    measured = np.maximum(paper,exterior)
    valid = np.isfinite(measured) & (abs(paper-exterior)<=.26*ppm)
    if valid.mean()<.93:
        return None
    stations = columns[valid]
    if (stations[0]>.85*ppm or view.shape[1]-1-stations[-1]>.85*ppm
            or np.diff(stations).max()>2.2*ppm):
        return None
    # Bound the parallel extension throughout the side, including the two
    # corners, and keep the transition fringe outside the new PNG.
    limits = []
    for group in np.array_split(np.arange(len(columns)),20):
        seen = group[valid[group]]
        if len(seen)<.77*len(group):
            return None
        limits.append(np.quantile(-measured[seen],.12))
    extent = int(np.floor(min(min(limits)-.14*ppm,.65*ppm)))
    if extent<.29*ppm:
        return None
    strip = printed_extension(atlas,view,frame,extent,ppm,backed=True)
    if strip is None:
        return None
    return cv.cvtColor(np.concatenate((strip,view)),cv.COLOR_BGR2BGRA),extent


def booklet_candidates(view, cuts, donors, image_shape, turn, atlas, ppm, *, picture=None, face=None, colour=None):
    if atlas is not None:
        raw, frame = atlas
        outside = round(2.55*ppm)
        edge_to_raw = np.linalg.inv(frame) @ edge_mappings(*image_shape)[turn]
        parallel = backed_booklet_strip(view,edge_to_raw,raw,face,colour,ppm)
        if parallel is not None:
            yield parallel
        sample = aligned_band(raw,edge_to_raw,outside,round(1.05*ppm),view.shape[1],cut=cuts)
        registered = render_registered_booklet_line(view,cuts,sample,colour,outside,ppm)
        if registered is not None:
            yield registered
        matched = render_stitched_booklet_extension(view,cuts,donors,sample,outside,ppm,matched_face=True)
        if matched is not None:
            yield matched
        raster_strip = render_booklet_raster_rail(view,cuts,sample,picture,face,outside,ppm)
        if raster_strip is not None:
            yield raster_strip
        for boundary in (face,picture):
            confirmed_line = render_booklet_confirmed_line(view,cuts,sample,boundary,outside,ppm)
            if confirmed_line is not None:
                yield confirmed_line
        assembled = render_stitched_booklet_extension(view,cuts,donors,sample,outside,ppm)
        if assembled is not None:
            yield assembled
    native = render_native_extension(view,cuts,donors,ppm)
    if native is not None:
        yield native


def audit_booklet_recovery(image, scans, frames, side, ppm, atlas, *, full_scan=False, registered_print=False,
                           edge_evidence=None):
    cv.setRNGSeed(1)
    observed = (observations(image,scans,ppm)[0] if full_scan
                else inspect_booklet_edges(image,scans,frames,ppm))
    if observed is None:
        return None
    result = assessment(observed,ppm)
    relevant = {side}|{entry['side'] for key in ('findings','unmeasured') for entry in result[key]}
    raster,paper,grounded = {},{},{}
    evidence = {} if edge_evidence is None else edge_evidence
    colour = {} if registered_print else None
    material = measure_booklet(image,scans,ppm,sides=sorted(relevant),raster=raster,source_frames=frames,
                               paper=paper,edge_evidence=evidence,atlas=atlas,grounded_raster=grounded,colour_ink=colour)
    result = confirm_booklet_material(result,material,ppm,raster=raster,paper=paper,edge_evidence=evidence)
    if colour:
        result = confirm_registered_booklet_sections(result,material,grounded,paper,evidence,colour,ppm)
    return result,paper,grounded


def new_booklet_flags(before, after):
    old = {(item['side'],item['kind']) for item in before['findings'] if not item.get('within_tolerance')}
    current = {(item['side'],item['kind']) for item in after['findings'] if not item.get('within_tolerance')}
    uncertainty = {item['side'] for item in after['unmeasured']}-{item['side'] for item in before['unmeasured']}
    return {side for side,_ in current-old}|uncertainty


def carry_unchanged_booklet_sides(before, after, original, expanded, side, turn, pad, ppm, *, allow_partial=False,
                                  native_line=False):
    """Keep side evidence when a straight recovery only adds pixels along one axis."""
    extent = .85 if native_line else .25
    if not 0<pad<=extent*ppm or len(expanded)!=len(original)+pad:
        return None
    kept = expanded[pad:]
    if original.shape[2] == 3:
        same = np.all(kept[:,:,3]==255) and np.array_equal(kept[:,:,:3],original)
    else:
        same = np.array_equal(kept,original)
    if not same:
        return None
    if not allow_partial and any(item['side']==side for key in ('findings','unmeasured') for item in after[key]):
        return None
    next_side = SIDES[(turn+1)%4]
    previous_side = SIDES[(turn-1)%4]
    cover = pad+max(2,round(.33*ppm))
    for item in after['findings']:
        start,stop = item['span_px']
        if ((item['side']==next_side and start<cover)
                or (item['side']==previous_side and stop>after['side_lengths'][previous_side]-cover)):
            return None

    def unchanged(entry):
        if entry['side']!=next_side:
            return entry
        start,stop = entry['span_px']
        return dict(entry,span_px=[start+pad,stop+pad])

    result = dict(after)
    for key in ('findings','unmeasured','confirmed_sections'):
        result[key] = [unchanged(entry) for entry in before.get(key,()) if entry['side']!=side]
        result[key].extend(entry for entry in after.get(key,()) if entry['side']==side)
    # A new unmeasured point at the restored corner still needs review.
    for item in after['unmeasured']:
        start,stop = item['span_px']
        at_corner = ((item['side']==next_side and start<cover)
                     or (item['side']==previous_side and stop>after['side_lengths'][previous_side]-cover))
        if at_corner and not any(existing['side']==item['side'] and existing['span_px'][0]<=stop
                                 and existing['span_px'][1]>=start for existing in result['unmeasured']):
            return None
    result['status'] = ('conflict' if any(not entry.get('within_tolerance') for entry in result['findings'])
                        else 'unmeasured' if result['unmeasured'] else 'verified')
    return result


def expanded_booklet_frames(frames, atlas, side, pad):
    shift = np.eye(3)
    if side=='top':
        shift[1,2] = pad
    elif side=='left':
        shift[0,2] = pad
    shifted = {name:(shift @ np.asarray(matrix)).tolist() for name,matrix in frames.items()}
    return shifted,(atlas[0],shift@atlas[1]) if atlas is not None else None


def recheck_white_overlap(image, view, cuts, scans, frames, side, turn, donors, raster, ppm, atlas):
    """Keep the wider white-lid cut only after a complete source recheck."""
    if atlas is None or view.shape[2]!=3:
        return None
    raw, frame = atlas
    outside = round(2.55*ppm)
    edge_to_raw = np.linalg.inv(frame) @ edge_mappings(*image.shape[:2])[turn]
    sample = aligned_band(raw,edge_to_raw,outside,round(1.05*ppm),view.shape[1],cut=cuts)
    proposal = render_white_overlap_rail(view,cuts,sample,donors,raster,outside,ppm)
    if proposal is None:
        return None
    expanded,pad = proposal
    new_cut = (expanded[:,:,3]>=128).argmax(axis=0)
    if not follows_booklet_shape(cuts,new_cut,pad,None,ppm):
        return None
    fixed = np.ascontiguousarray(np.rot90(expanded,-turn))
    shifted, shifted_atlas = expanded_booklet_frames(frames,atlas,side,pad)
    audited = audit_booklet_recovery(fixed,scans,shifted,side,ppm,shifted_atlas,full_scan=True,registered_print=True)
    if audited is None or audited[0]['status']!='verified':
        return None
    checked = audited[0]
    checked['repaired'] = [dict(side=side,kind='straight white-lid booklet edge recovered from overlap',pixels=pad)]
    checked['size_mm'] = [round(size/ppm,1) for size in fixed.shape[1::-1]]
    checked['booklet_source_frames'] = shifted
    return fixed,checked


def straight_recovery(view, pad, cuts, ppm):
    """Keep the largest full-width rectangle within a verified extension."""
    if pad < 2 or np.any(cuts) or view.shape[2] != 4:
        return 0
    alpha = view[:pad, :, 3]
    partial = np.flatnonzero((alpha < 255).any(axis=1))
    if not len(partial):
        return 0
    trim = int(partial[-1]) + 1
    # Never recut the old image, bridge an opening or remove a real corner.
    if trim >= pad or trim > .18*ppm or np.any(np.diff(alpha.astype(np.int16), axis=0) < 0):
        return 0
    return trim


def recheck_native_extension(image, scans, review, frames, donors, ppm, *, prior_paper, prior_raster,
                             atlas=None, finished=(), colour_edges=None):
    old_findings = {(item['side'],item['kind']) for item in review['findings'] if not item.get('within_tolerance')}
    old_severity = sum((x['span_px'][1]-x['span_px'][0])*x.get('depth_mm',0.)
                       for x in review['findings'] if x['kind']=='missing_paper')
    for turn,side in enumerate(SIDES):
        if side in finished or not donors.get(side) or (side,'retained_backing') in old_findings:
            continue
        if not any(item['side']==side for key in ('findings','unmeasured') for item in review[key]):
            continue
        view = np.rot90(image,turn)
        cuts = ((view[:,:,3]>=128).argmax(axis=0) if view.shape[2]==4
                else np.zeros(view.shape[1],np.int32))
        if (side,'missing_paper') in old_findings:
            repaired = recheck_white_overlap(image,view,cuts,scans,frames,side,turn,donors[side],
                                             prior_raster.get(side),ppm,atlas)
            if repaired is not None:
                return repaired
        tried = set()
        previous_full_pad = np.inf
        for native_view,pad in booklet_candidates(view,cuts,donors[side],image.shape[:2],turn,atlas,ppm,
                                                   picture=prior_raster.get(side),face=prior_paper.get(side),
                                                   colour=(colour_edges or {}).get(side)):
            covered_margin = limit_white_booklet_extension(view,cuts,native_view,pad,ppm)
            if covered_margin is None:
                continue
            native_view,pad = covered_margin
            new_cut = (native_view[:,:,3]>=128).argmax(axis=0)
            if not follows_booklet_shape(cuts,new_cut,pad,None,ppm,allow_pending=True):
                continue
            # Every proposal only changes the native strip and its narrow
            # antialiasing fringe. The remainder is copied from the old PNG.
            signature = pad,native_view[:pad+round(2.55*ppm)].tobytes()
            if signature in tried:
                continue
            tried.add(signature)
            fixed = np.ascontiguousarray(np.rot90(native_view,-turn))
            shifted,shifted_atlas = expanded_booklet_frames(frames,atlas,side,pad)
            audited = audit_booklet_recovery(fixed,scans,shifted,side,ppm,shifted_atlas)
            if audited is None:
                continue
            candidate,paper,grounded = audited
            in_shape = follows_booklet_shape(cuts,new_cut,pad,paper.get(side),ppm)
            new_flags = new_booklet_flags(review,candidate)
            if new_flags and in_shape and view.shape[2]==3 and 0<pad<=.65*ppm:
                original = native_view[pad:]
                kept_all = (len(original)==len(view) and np.all(original[:,:,3]==255)
                            and np.array_equal(original[:,:,:3],view))
                clean = not any(item['kind']=='retained_backing' for item in candidate['findings'])
                if (kept_all and clean
                        and measured_booklet_gain(prior_paper.get(side),paper.get(side),cuts,new_cut,pad,ppm)):
                    # Adding proven paper can resolve an unmeasured area
                    # well enough to find that a shorter margin still
                    # needs work. Keep those findings on the final PNG.
                    new_flags.clear()
            if new_flags and in_shape and side not in new_flags:
                # Reprojecting an unchanged side can pick up a lower page
                # that was already resolved during the previous audit.
                carried = carry_unchanged_booklet_sides(review,candidate,view,native_view,side,turn,pad,ppm,
                                                        allow_partial=True,native_line=True)
                if carried is not None:
                    candidate = carried
                    new_flags = new_booklet_flags(review,candidate)
            if new_flags:
                # The narrow reprojection can mistake another page for the
                # edge on an adjacent side. Verify the whole scan before
                # discarding a small, straight, proven recovery.
                clear_side = all(item['side']!=side for key in ('findings','unmeasured') for item in candidate[key])
                if (pad>=previous_full_pad or not in_shape or side in new_flags or not clear_side
                        or not 0<pad<=.25*ppm):
                    continue
                previous_full_pad = pad
                audited = audit_booklet_recovery(fixed,scans,shifted,side,ppm,shifted_atlas,full_scan=True)
                if audited is None:
                    continue
                candidate,paper,grounded = audited
                if new_booklet_flags(review,candidate):
                    candidate = carry_unchanged_booklet_sides(review,candidate,view,native_view,side,turn,pad,ppm)
                    if candidate is None:
                        continue
                in_shape = follows_booklet_shape(cuts,new_cut,pad,paper.get(side),ppm)
            new_findings = {(item['side'],item['kind']) for item in candidate['findings'] if not item.get('within_tolerance')}
            unresolved = {item['side'] for item in candidate['unmeasured']}
            severity = sum((x['span_px'][1]-x['span_px'][0])*x.get('depth_mm',0.)
                           for x in candidate['findings'] if x['kind']=='missing_paper')
            if not in_shape:
                continue
            measured_gain = measured_booklet_gain(prior_paper.get(side),paper.get(side),cuts,new_cut,pad,ppm)
            raster_gain = measured_booklet_gain(prior_raster.get(side),grounded.get(side),cuts,new_cut,pad,ppm)
            # A partial improvement can leave the generic warning in place.
            # The same physical edge must be measured again in that case.
            if not (severity < .85*old_severity or len(unresolved) < len({x['side'] for x in review['unmeasured']})
                    or len(new_findings)<len(old_findings) or measured_gain or raster_gain):
                continue
            candidate['repaired'] = [dict(side=side,kind='original booklet edge recovered',pixels=pad)]
            candidate['size_mm'] = [round(size/ppm,1) for size in fixed.shape[1::-1]]
            candidate['booklet_source_frames'] = shifted
            return fixed,candidate
    return None


def recheck_booklet_trim(image, scans, review, frames, paper, evidence, ppm, atlas):
    """Keep a tighter cut only after confirming that it removed a measured outside strip."""
    for side in SIDES:
        optical = evidence.get(side)
        if side not in paper or not any(f['side']==side for key in ('findings','unmeasured') for f in review[key]):
            continue
        upper = optical[-1] if optical is not None else None
        boundary = (optical[0],upper) if upper is not None and np.isfinite(upper).mean()>=.58 else paper[side]
        turn = SIDES.index(side)
        view = np.rot90(image,turn)
        candidate = straight_booklet_trim(view,boundary,ppm)
        if candidate is None:
            continue
        fixed = np.ascontiguousarray(np.rot90(candidate,-turn))
        cv.setRNGSeed(1)
        observed = inspect_booklet_edges(fixed,scans,frames,ppm)
        if observed is None:
            continue
        checked = assessment(observed,ppm)
        focus = {side}|{f['side'] for key in ('findings','unmeasured') for f in checked[key]}
        material = {}
        optical_next = {}
        raster = {}
        source = measure_booklet(fixed,scans,ppm,sides=sorted(focus),source_frames=frames,atlas=atlas,
                                 paper=material,edge_evidence=optical_next,raster=raster)
        checked = confirm_booklet_material(checked,source,ppm,paper=material,raster=raster,edge_evidence=optical_next)
        old_types = {(f['side'],f['kind']) for f in review['findings'] if not f.get('within_tolerance')}
        new_types = {(f['side'],f['kind']) for f in checked['findings'] if not f.get('within_tolerance')}
        if new_types-old_types:
            continue
        def remaining(section, edge):
            return sum(f['span_px'][1]-f['span_px'][0]
                       for key in ('findings','unmeasured') for f in section[key] if f['side']==edge)
        if any(remaining(checked,s)>remaining(review,s)+.20*ppm for s in SIDES if s!=side):
            continue
        before = (view[:,:,3]>=128).argmax(axis=0) if view.shape[2]==4 else np.zeros(view.shape[1],int)
        move = (candidate[:,:,3]>=128).argmax(axis=0)-before
        if checked['status']!='verified' and remaining(review,side)-remaining(checked,side)<2.8*ppm:
            continue
        checked['repaired'] = [*review.get('repaired',()),
                               dict(side=side,kind='measured booklet backing or lower page removed',
                                    pixels=0,trimmed_px=int(move.max()))]
        checked['size_mm'] = [round(size/ppm,1) for size in image.shape[1::-1]]
        checked['booklet_source_frames'] = frames
        return fixed,checked
    return None


def booklet_source_palette(scans):
    palettes = []
    for path in scans:
        raw = cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is not None:
            palettes.append(backing_palette(raw))
    return np.concatenate(palettes) if palettes else np.empty((0,3),np.float32)


def remove_registered_corner_backing(image, sections, palette, atlas, ppm, *, include_fringe=False):
    """Remove only a small, connected speck of the calibrated scanner colour."""
    turns = set()
    for section in sections:
        side = section['side']
        turn = SIDES.index(side)
        length = image.shape[1 if turn%2==0 else 0]
        start, stop = section['span_px']
        if stop-start<=3.5*ppm and min(start,length-1-stop)<=.25*ppm:
            turns.add((turn+(stop>length/2))%4)
    tint = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.,1:]
    if not turns or not len(tint):
        return None
    native,frame = atlas
    size = round(1.1*ppm)
    cleaned = None
    for turn in sorted(turns):
        mapping = np.linalg.inv(frame) @ edge_mappings(*image.shape[:2])[turn]
        source = cv.warpPerspective(native,mapping,(size,size),flags=cv.WARP_INVERSE_MAP|cv.INTER_CUBIC)
        tip = np.rot90(image,turn)[:size,:size]
        source_lab = cv.cvtColor(source[:,:,:3],cv.COLOR_BGR2LAB).astype(np.float32)
        tip_lab = cv.cvtColor(tip[:,:,:3],cv.COLOR_BGR2LAB).astype(np.float32)
        nearest = np.linalg.norm(source_lab[:,:,None,1:]-tint,axis=-1).min(axis=2)
        coherent = np.linalg.norm(source_lab[:,:,1:]-tip_lab[:,:,1:],axis=-1)<=5.
        covered = coherent.copy()
        if tip.shape[2]==4:
            covered &= tip[:,:,3]>0
        if source.shape[2]==4:
            covered &= source[:,:,3]>=250
        backing = (nearest<=5.2) & covered
        _, labels = cv.connectedComponents(backing.astype(np.uint8))
        joined = np.intersect1d(labels[0],labels[:,0])
        remove = np.isin(labels,joined[joined>0])
        if include_fringe and remove.any():
            # A single mixed pixel can sit between the backing and the white
            # paper. Remove it only beside the measured backing, in the same
            # hue and exposure. The brighter paper fibres stay opaque.
            kernel = cv.getStructuringElement(cv.MORPH_CROSS,(3,3))
            neighbours = cv.dilate(remove.astype(np.uint8),kernel)>0
            light = source_lab[:,:,0]
            backing_light = cv.dilate(np.where(remove,light,0.),kernel)
            remove |= neighbours & covered & (nearest<=7.7) & (light<=backing_light+9.)
        if 2<=np.count_nonzero(remove)<=.35*ppm*ppm:
            if cleaned is None:
                cleaned = image.copy() if image.shape[2]==4 else cv.cvtColor(image,cv.COLOR_BGR2BGRA)
            np.rot90(cleaned,turn)[:size,:size,3][remove] = 0
    return cleaned


def recheck_registered_booklet_corner(image, scans, review, frames, ppm, atlas):
    """Correct a single measured corner speck and recheck the complete crop."""
    if atlas is None or review['unmeasured'] or len(review['findings'])!=1:
        return None
    issue, = review['findings']
    start, stop = issue['span_px']
    if issue['kind']!='retained_backing' or stop-start>.85*ppm or issue.get('depth_mm',1.)>.50:
        return None
    if min(start,review['side_lengths'][issue['side']]-1-stop)>.25*ppm:
        return None
    cleaned = remove_registered_corner_backing(image,[issue],booklet_source_palette(scans),atlas,ppm,include_fringe=True)
    if cleaned is None:
        return None
    result = audit_booklet_recovery(cleaned,scans,frames,issue['side'],ppm,atlas,full_scan=True,registered_print=True)
    if result is None or result[0]['status']!='verified':
        return None
    checked = result[0]
    checked['repaired'] = [dict(issue,kind='measured booklet corner backing removed')]
    checked['size_mm'] = [round(size/ppm,1) for size in image.shape[1::-1]]
    checked['booklet_source_frames'] = frames
    return cleaned,checked


def finish_booklet_recovery(image, scans, review, frames, ppm, atlas):
    """Try the registered straight rail if a first pass still cuts off paper."""
    missing = {f['side'] for f in review['findings'] if f['kind']=='missing_paper' and not f.get('within_tolerance')}
    if atlas is None or len(missing)!=1:
        return None
    side, = missing
    colours = {}
    measure_booklet(image,scans,ppm,sides=(side,),source_frames=frames,paper={},colour_edges=colours)
    if side not in colours:
        return None
    palette = booklet_source_palette(scans)
    if not len(palette):
        return None
    turn = SIDES.index(side)
    view = np.rot90(image,turn)
    cuts = (view[:,:,3]>=128).argmax(axis=0) if view.shape[2]==4 else np.zeros(view.shape[1],int)
    raw, frame = atlas
    outside = round(2.55*ppm)
    to_raw = np.linalg.inv(frame) @ edge_mappings(*image.shape[:2])[turn]
    sample = aligned_band(raw,to_raw,outside,round(1.05*ppm),len(cuts),cut=cuts)
    recovered = refine_registered_booklet_line(view,cuts,sample,colours[side],palette,outside,ppm)
    if recovered is None:
        return None
    expanded,pad = recovered
    new_cut = (expanded[:,:,3]>=128).argmax(axis=0)
    if not follows_booklet_shape(cuts,new_cut,pad,None,ppm):
        return None
    fixed = np.ascontiguousarray(np.rot90(expanded,-turn))
    shift = np.eye(3)
    if side=='top':
        shift[1,2] = pad
    if side=='left':
        shift[0,2] = pad
    shifted = {name:(shift @ np.asarray(matrix)).tolist() for name,matrix in frames.items()}
    shifted_atlas = raw,shift@frame
    observed = audit_booklet_recovery(fixed,scans,shifted,side,ppm,shifted_atlas,full_scan=True,registered_print=True)
    if observed is None:
        return None
    checked = observed[0]
    if new_booklet_flags(review,checked) or any(f['side']==side for f in checked['findings']):
        return None
    if checked['status']=='verified':
        cleaned = remove_registered_corner_backing(fixed,checked['confirmed_sections'],palette,shifted_atlas,ppm)
        if cleaned is not None:
            followup = audit_booklet_recovery(cleaned,scans,shifted,side,ppm,shifted_atlas,full_scan=True,
                                              registered_print=True)
            if followup is not None and followup[0]['status']=='verified':
                fixed,checked = cleaned,followup[0]
    checked['repaired'] = [dict(side=side,kind='straight booklet edge recovered from the TIFFs',pixels=pad)]
    checked['size_mm'] = [round(size/ppm,1) for size in fixed.shape[1::-1]]
    checked['booklet_source_frames'] = shifted
    return fixed,checked


def confirm_final_booklet_source(image, scans, review, frames, ppm, atlas):
    """Verify remaining questions on the actual rendered page and registered TIFFs."""
    focus = {item['side'] for key in ('findings','unmeasured') for item in review[key]}
    if not focus or not frames:
        return review
    raster, paper, evidence, grounded, colour = {}, {}, {}, {}, {}
    material = measure_booklet(image,scans,ppm,sides=sorted(focus),source_frames=frames,
                               raster=raster,paper=paper,edge_evidence=evidence,atlas=atlas,
                               grounded_raster=grounded,colour_ink=colour)
    review = confirm_booklet_material(review,material,ppm,raster=raster,paper=paper,edge_evidence=evidence)
    return confirm_registered_booklet_sections(review,material,grounded,paper,evidence,colour,ppm)


def matching_booklet_corner_backing(source, corner, zero, ppm):
    """Use the local scanner colour and only remove a connected corner speck."""
    lab = cv.cvtColor(source,cv.COLOR_BGR2LAB).astype(np.float32)
    sample = lab[:zero-round(.24*ppm),round(.32*ppm):]
    if not sample.size:
        return None
    backing = np.median(sample,axis=(0,1))
    spread = np.linalg.norm(sample-backing,axis=2)
    if backing[0]<125. or np.linalg.norm(backing[1:]-128.)<12. or np.quantile(spread,.90)>5.:
        return None
    raw = lab[zero:]
    final = cv.cvtColor(corner[:,:,:3],cv.COLOR_BGR2LAB).astype(np.float32)
    difference = raw-backing
    matching = (np.linalg.norm(difference[:,:,1:],axis=2)<=5.2) & (abs(difference[:,:,0])<=14.)
    # Sleeve can level the exposure after assembling the partial scans.
    # Compare hue directly and allow only a small, uniform brightness shift.
    adjustment = float(np.median(final[:,:,0]-raw[:,:,0]))
    matching &= abs(adjustment)<=22.
    matching &= (np.linalg.norm(raw[:,:,1:]-final[:,:,1:],axis=2)<=4.5)
    matching &= (abs(final[:,:,0]-raw[:,:,0]-adjustment)<=8.) & (corner[:,:,3]>0)
    _, labels = cv.connectedComponents(matching.astype(np.uint8))
    touch = np.unique(labels[0,:max(2,round(1.05*ppm))])
    remove = np.isin(labels,touch[touch>0])
    if not 3<=np.count_nonzero(remove)<=.35*ppm*ppm:
        return None
    if remove[-1].any() or remove[:,-1].any():
        return None
    return remove


def recheck_tiff_booklet_corner(image, scans, review, frames, ppm, atlas):
    """Try a corner matte from the TIFF when the stitched view cannot verify it."""
    if not frames or image.shape[2]!=4:
        return None
    height, width = image.shape[:2]
    gray = cv.cvtColor(image,cv.COLOR_BGRA2GRAY)
    mask = image[:,:,3]>=128
    zero = round(.74*ppm)
    reach = round(.36*ppm)
    for section in review['unmeasured']:
        start, stop = section['span_px']
        side = section['side']
        turn = SIDES.index(side)
        view = np.rot90(image,turn)
        length = view.shape[1]
        if stop-start>3.5*ppm or min(start,length-1-stop)>.25*ppm:
            continue
        end = stop>length/2
        span = min(length,round(3.75*ppm))
        pose = edge_mappings(height,width)[turn]
        along = (-1,length-1) if end else (1,0)
        position = pose @ np.float64([[along[0],0,along[1]],[0,1,-zero],[0,0,1]])
        order = slice(None,None,-1 if end else 1)
        corner = view[:reach,order][:,:span]
        for path in scans:
            raw = cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            if raw is None:
                continue
            frame = checked_tile_frame(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,mask,frames.get(tile_key(path, scans)))
            if frame is None:
                continue
            transform = np.linalg.inv(frame) @ position
            vertices = np.float32([[[0,0],[span-1,0],[0,zero+reach-1],[span-1,zero+reach-1]]])
            locations = cv.perspectiveTransform(vertices,transform)[0]
            if np.any(locations<2.) or np.any(locations>np.asarray(raw.shape[1::-1])-3.):
                continue
            source = cv.warpPerspective(raw,transform,(span,zero+reach),flags=cv.WARP_INVERSE_MAP|cv.INTER_CUBIC)
            remove = matching_booklet_corner_backing(source,corner,zero,ppm)
            if remove is None:
                continue
            fixed = image.copy()
            np.rot90(fixed,turn)[:reach,order][:,:span,3][remove] = 0
            result = audit_booklet_recovery(fixed,scans,frames,side,ppm,atlas,full_scan=True,registered_print=True)
            if result is None or new_booklet_flags(review,result[0]):
                continue
            measured = result[0]
            if any(item['side']==side and item['span_px'][0]<=stop and item['span_px'][1]>=start
                   for key in ('unmeasured','findings') for item in measured[key]):
                continue
            measured['repaired'] = [*review.get('repaired',()),
                                    dict(side=side,kind='scanner backing at the booklet corner removed',
                                         pixels=0,trimmed_px=int(np.count_nonzero(remove)))]
            measured['booklet_source_frames'] = frames
            measured['size_mm'] = [round(size/ppm,1) for size in image.shape[1::-1]]
            return fixed,measured
    return None


def booklet_overlap_tiles(image, scans, review, frames, ppm):
    """Sample calibrated TIFF strips in the coordinate system of the export."""
    focus = [side for side in SIDES
             if any(item['side']==side for item in review['unmeasured'])
             and not any(item['side']==side for item in review['findings'])]
    if not frames or not focus:
        return None
    gray = cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    mask = image[:,:,3]>=128 if image.shape[2]==4 else np.ones(gray.shape,np.bool_)
    outside, inside = round(3.7*ppm), overlap_inside_depth(ppm)
    mappings = edge_mappings(*image.shape[:2])
    samples = {side:[] for side in focus}
    cuts = {side:np.rot90(mask,SIDES.index(side)).argmax(axis=0) for side in focus}
    stations = {side:np.arange(3,len(cuts[side])-3,max(1,round(.16*ppm))) for side in focus}
    for path in scans:
        raw = cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        frame = checked_tile_frame(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,mask,frames.get(tile_key(path, scans)))
        if frame is None:
            continue
        palette = backing_palette(raw)
        inverse = np.linalg.inv(frame)
        for side in focus:
            turn = SIDES.index(side)
            aligned = aligned_band(raw,inverse@mappings[turn],outside,inside,len(cuts[side]),cut=cuts[side])
            if aligned is None:
                continue
            band,covered = aligned
            columns = stations[side]
            boundary = scanner_paper_edge(band,covered,palette,columns,outside,ppm)
            if not np.isfinite(boundary).any():
                continue
            lit,shadow = booklet_edge_exposure(band,covered,columns,boundary,outside,ppm)
            if lit.any() or shadow.any():
                samples[side].append((band,covered,boundary,lit,shadow))
    return samples,cuts,stations,outside,inside


def recover_booklet_overlap_shadow(image, scans, review, frames, ppm, *, tiles=None):
    """Find a registered, unshadowed source for a still uncertain side."""
    if tiles is None:
        tiles = booklet_overlap_tiles(image,scans,review,frames,ppm)
    if tiles is None:
        return None
    samples,cuts,stations,outside,inside = tiles
    mask = image[:,:,3]>=128 if image.shape[2]==4 else np.ones(image.shape[:2],np.bool_)
    best = None
    for side in samples:
        turn = SIDES.index(side)
        view = np.rot90(image,turn)
        columns = np.arange(view.shape[1])
        rows = np.minimum(cuts[side]+np.arange(inside)[:,None],len(view)-1)
        output = np.ascontiguousarray(view[rows,columns,:3])
        opaque = np.rot90(mask,turn)[rows,columns]
        for shaded in samples[side]:
            if not shaded[-1].any():
                continue
            for bright in samples[side]:
                if bright is shaded or not bright[-2].any():
                    continue
                patch = replace_shadowed_booklet_strip(output,shaded,bright,outside,stations[side],ppm)
                if patch is None:
                    continue
                affected = opaque[:len(patch)] & np.any(output[:len(patch)]!=patch,axis=2)
                pixels = int(affected.sum())
                if pixels and (best is None or pixels>best[0]):
                    best = pixels,side,turn,rows[:len(patch)],columns,affected,patch
    if best is None:
        return None
    pixels,side,turn,rows,columns,affected,patch = best
    cleaned = image.copy()
    view = np.rot90(cleaned,turn)
    row_index,column_index = np.nonzero(affected)
    view[rows[row_index,column_index],columns[column_index],:3] = patch[affected]
    return cleaned,dict(side=side,changed_pixels=pixels,
                        span_px=[int(column_index.min()),int(column_index.max())])


def recheck_lit_booklet_tail(image, scans, review, frames, ppm, atlas, tiles):
    """Keep a partial wider cut only if an actual doubtful section clears."""
    if tiles is None or image.shape[2]!=3:
        return None
    samples,_,stations,outside,_ = tiles
    for side,views in samples.items():
        previous = [entry['span_px'] for entry in review['unmeasured'] if entry['side']==side]
        if not previous or any(entry['side']==side for entry in review['findings']):
            continue
        turn = SIDES.index(side)
        view = np.rot90(image,turn)
        for dark in views:
            if not dark[-1].any():
                continue
            for bright in views:
                if bright is dark or not bright[-2].any():
                    continue
                proposal = render_lit_booklet_tail(view,dark,bright,outside,stations[side],ppm)
                if proposal is None:
                    continue
                expanded,pad = proposal
                new_cut = (expanded[:,:,3]>=128).argmax(axis=0)
                if not follows_booklet_shape(np.zeros(len(new_cut),np.int32),new_cut,pad,None,ppm):
                    continue
                candidate = np.ascontiguousarray(np.rot90(expanded,-turn))
                shifted,shifted_atlas = expanded_booklet_frames(frames,atlas,side,pad)
                inspected = audit_booklet_recovery(candidate,scans,shifted,side,ppm,shifted_atlas,
                                                  full_scan=True,registered_print=True)
                if inspected is None:
                    continue
                audit = inspected[0]
                if audit.get('reason') or any(item['side']==side for item in audit['findings']):
                    continue
                remaining = [entry['span_px'] for entry in audit['unmeasured'] if entry['side']==side]
                if any(not any(left-.17*ppm<=start and stop<=right+.17*ppm for left,right in previous)
                       for start,stop in remaining):
                    continue
                gain = sum(stop-start for start,stop in previous)-sum(stop-start for start,stop in remaining)
                if gain<5.*ppm:
                    continue
                checked = carry_unchanged_booklet_sides(review,audit,view,expanded,side,turn,pad,ppm,allow_partial=True)
                if checked is None:
                    continue
                checked['repaired'] = [*review.get('repaired',()),
                                       dict(side=side,kind='visible booklet margin recovered from overlap',pixels=pad)]
                checked['size_mm'] = [round(size/ppm,1) for size in candidate.shape[1::-1]]
                checked['booklet_source_frames'] = shifted
                if 'booklet_shadow_repair' in review:
                    checked['booklet_shadow_repair'] = review['booklet_shadow_repair']
                return candidate,checked
    return None


def finish_booklet_output(path, image, scans, review, frames, ppm, atlas, *, changed=False):
    checked = confirm_final_booklet_source(image,scans,review,frames,ppm,atlas)
    fixed = image
    corner = recheck_tiff_booklet_corner(image,scans,checked,frames,ppm,atlas)
    if corner is not None:
        fixed,checked = corner
    tiles = booklet_overlap_tiles(fixed,scans,checked,frames,ppm)
    overlap = (recover_booklet_overlap_shadow(fixed,scans,checked,frames,ppm,tiles=tiles)
               if tiles is not None else None)
    if overlap is not None:
        corrected,repair = overlap
        # A change in illumination does not prove a different paper boundary.
        # Keep the applicable cut evidence and measure the remaining doubts
        # again against the rendered PNG.
        measured = confirm_final_booklet_source(corrected,scans,checked,frames,ppm,atlas)
        if not new_booklet_flags(checked,measured):
            fixed,checked = corrected,measured
            checked['booklet_shadow_repair'] = repair
    rail = recheck_lit_booklet_tail(fixed,scans,checked,frames,ppm,atlas,tiles)
    if rail is not None:
        fixed,checked = rail
    if changed or fixed is not image:
        opaque = fixed.shape[2]==3
        pixels = cv.cvtColor(fixed,cv.COLOR_BGR2BGRA) if opaque else fixed
        save(Path(path),pixels,opaque=opaque)
    return checked


def finish_straight_margin(path, review, ppm, source_frames, *, scans=()):
    """Project a verified recovery inward only within newly added rows."""
    repairs = review.get('repaired', ())
    if (review.get('status')!='verified' or review.get('unmeasured') or review.get('findings')
            or len(repairs)!=1 or review.get('straight_margin')
            or repairs[0].get('kind')!='original booklet edge recovered'):
        return review
    side, pad = repairs[0]['side'], repairs[0]['pixels']
    frames = review.get('booklet_source_frames') or source_frames
    if not frames or not 1 < pad <= .5*ppm:
        return review
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=4:
        return review
    turn = SIDES.index(side)
    view = np.rot90(image,turn)
    if pad >= len(view):
        return review
    cuts = view[pad,:,3] < 255
    trim = straight_recovery(view,pad,cuts,ppm)
    if not trim:
        return review
    fixed = np.ascontiguousarray(np.rot90(view[trim:],-turn))
    shifted,_ = expanded_booklet_frames(frames,None,side,-trim)
    # The visible cut can move by a different distance in each column.
    # Even adjacent spans change coordinates. Only new measurements describe
    # the trimmed pixels, regardless of how the old depths were recorded.
    if scans:
        audited = audit_booklet_recovery(fixed,scans,shifted,side,ppm,None,registered_print=True)
        if audited is None or audited[0].get('reason'):
            return review
        checked = audited[0]
        if (checked.get('status')=='unmeasured' and not checked.get('findings')
                and checked.get('unmeasured') and len(set(scans))>=2
                and all(gap.get('side')==side for gap in checked['unmeasured'])):
            from scan_booklet_backing import review_backing
            checked = review_backing(path,scans,ppm,checked,shifted,None,candidate=fixed)
        if checked['status']!='verified' or checked.get('unmeasured') or checked.get('findings'):
            return review
    elif review.get('confirmed_sections') or review.get('source_samples'):
        return review
    else:
        checked = review
    height,width = fixed.shape[:2]
    result = dict(checked, booklet_source_frames=shifted,
                  side_lengths=dict(zip(SIDES,(width,height,width,height))),
                  size_mm=[round(width/ppm,1),round(height/ppm,1)],
                  repaired=[dict(repairs[0],pixels=pad-trim)],
                  straight_margin=dict(side=side,inset_px=trim,measured_pad_px=pad))
    save(Path(path),fixed,opaque=False)
    return result


def verify_booklet_gaps(path, scans, dpi, audit, *, source_frames=None, stitch=None):
    review = _verify_booklet_gaps(path, scans, dpi, audit, source_frames=source_frames, stitch=stitch)
    ppm = float(dpi or 0.) / 25.4
    if review.get('status') != 'verified' and source_frames:
        review = finish_booklet_review(path, scans, ppm, review, source_frames, stitch)
    review = finish_straight_margin(path, review, ppm, source_frames, scans=scans)
    if review.get('status') != 'verified':
        from scan_leaf_transition import verify_short_spans
        review = verify_short_spans(path,scans,review,review.get('booklet_source_frames') or source_frames,ppm)
    if review.get('status') != 'verified' and source_frames and stitch:
        from scan_booklet_backing import recover_small_straight_margin
        current = review.get('booklet_source_frames') or source_frames
        adjusted = stitch
        # Left/top recovery changes the atlas origin. The same transform
        # must account for every contributing TIFF before it can be used.
        keys = set(current) & set(source_frames)
        transforms = [np.asarray(current[k]) @ np.linalg.inv(source_frames[k]) for k in sorted(keys)]
        if transforms and all(np.allclose(t, transforms[0], atol=1e-7, rtol=0.) for t in transforms):
            adjusted = dict(stitch, frame=(transforms[0] @ np.asarray(stitch['frame'])).tolist())
            review = recover_small_straight_margin(path,scans,ppm,review,current,adjusted)
            if review.get('status') != 'verified':
                from scan_booklet_rectify import recover_curved_margin
                current = review.get('booklet_source_frames') or current
                # The narrow recovery can itself move the image origin.
                transforms = [np.asarray(current[k]) @ np.linalg.inv(source_frames[k]) for k in sorted(keys)]
                if all(np.allclose(t, transforms[0], atol=1e-7, rtol=0.) for t in transforms):
                    adjusted = dict(stitch, frame=(transforms[0] @ np.asarray(stitch['frame'])).tolist())
                    review = recover_curved_margin(path,scans,ppm,review,current,adjusted)
    return review


def finish_booklet_review(path, scans, ppm, review, source_frames, stitch):
    if review.get('status') == 'verified':
        return review
    if stitch:
        from scan_booklet_leaf import retry_leaf
        try:
            review = retry_leaf(path, scans, ppm, review, review.get('booklet_source_frames') or source_frames,
                                dict(stitch, placements=source_frames))
        except (OSError, ValueError, MemoryError, cv.error, np.linalg.LinAlgError, KeyError):
            return review
        if review.get('status') == 'verified':
            return review
    from scan_booklet_backing import review_backing
    try:
        return review_backing(path, scans, ppm, review,
                              review.get('booklet_source_frames') or source_frames, stitch)
    except (OSError, ValueError, MemoryError, cv.error, np.linalg.LinAlgError, KeyError):
        return review


def _verify_booklet_gaps(path, scans, dpi, audit, *, source_frames=None, stitch=None):
    ppm = float(dpi or 0.) / 25.4
    if len(scans) < 2 or not 5 <= ppm <= 78 or audit['status'] == 'verified':
        return audit
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if not is_large_sheet(image, ppm):
        return audit
    faces = {}
    if image.shape[2] == 3 and audit.get('unmeasured'):
        recover_jacket_overlaps(path, scans, dpi, face_evidence=faces, repair=False)
        audit = corroborate_booklet_audit(audit, faces, ppm)
    if audit.get('reason') and source_frames:
        height,width = image.shape[:2]
        lengths = dict(zip(SIDES,(width,height,width,height)))
        checks = [dict(side=side,span_px=[3,length-4],coverage=0.)
                  for side,length in lengths.items()]
        audit = dict(status='unmeasured',unmeasured=checks,findings=[],side_lengths=lengths)
    interest = {section['side'] for key in ('unmeasured', 'findings') for section in audit.get(key, ())}
    if not interest:
        return audit
    raster = {}
    paper = {}
    evidence = {}
    grounded = {}
    native = {} if source_frames else None
    atlas = booklet_atlas(image,stitch) if source_frames else None
    colour_edges = {} if atlas is not None else None
    measurements = measure_booklet(image, scans, ppm, sides=sorted(interest), raster=raster,
                                   source_frames=source_frames,native=native,paper=paper,edge_evidence=evidence,
                                   atlas=atlas,grounded_raster=grounded,colour_edges=colour_edges)
    review = confirm_booklet_material(audit,measurements,ppm,raster=raster,paper=paper,edge_evidence=evidence)
    if source_frames and review['status']!='verified':
        corner = recheck_registered_booklet_corner(image,scans,review,source_frames,ppm,atlas)
        if corner is not None:
            fixed,checked = corner
            save(Path(path),fixed,opaque=False)
            return checked
        trimmed = recheck_booklet_trim(image,scans,review,source_frames,paper,evidence,ppm,atlas)
        if trimmed is not None:
            fixed,checked = trimmed
            save(Path(path),fixed,opaque=False)
            return checked
        # A lower leaf is not extra artwork to attach to the current page.
        for side, optical in evidence.items():
            upper = optical[-1]
            if upper is not None and np.isfinite(upper).mean()>=.58:
                native.pop(side,None)
    if source_frames and native and review['status']!='verified':
        restored = recheck_native_extension(image,scans,review,source_frames,native,ppm,prior_paper=paper,
                                            prior_raster=grounded,atlas=atlas,colour_edges=colour_edges)
        if restored is not None:
            fixed,checked = restored
            repairs = list(checked['repaired'])
            # A large booklet can lose print on more than one edge. Each
            # subsequent side must be measured against the actual new PNG.
            for _ in range(len(SIDES)-1):
                finished = {item['side'] for item in repairs}
                open_sides = {item['side'] for key in ('findings','unmeasured') for item in checked[key]}-finished
                if checked['status']=='verified' or not open_sides:
                    break
                frames = checked['booklet_source_frames']
                continued_atlas = None
                if atlas is not None:
                    shift = np.eye(3)
                    shift[0,2] = sum(x['pixels'] for x in repairs if x['side']=='left')
                    shift[1,2] = sum(x['pixels'] for x in repairs if x['side']=='top')
                    continued_atlas = atlas[0],shift @ atlas[1]
                next_native, next_paper, next_raster = {}, {}, {}
                next_colour = {} if continued_atlas is not None else None
                measure_booklet(fixed,scans,ppm,sides=sorted(open_sides),source_frames=frames,
                                native=next_native,paper=next_paper,grounded_raster=next_raster,atlas=continued_atlas,
                                colour_edges=next_colour)
                restored = recheck_native_extension(fixed,scans,checked,frames,next_native,ppm,
                                                    prior_paper=next_paper,prior_raster=next_raster,
                                                    atlas=continued_atlas,finished=finished,colour_edges=next_colour)
                if restored is None:
                    break
                fixed,checked = restored
                repairs += checked['repaired']
            if checked['status']=='conflict' and atlas is not None:
                shift = np.eye(3)
                shift[0,2] = sum(x['pixels'] for x in repairs if x['side']=='left')
                shift[1,2] = sum(x['pixels'] for x in repairs if x['side']=='top')
                finished = finish_booklet_recovery(fixed,scans,checked,checked['booklet_source_frames'],ppm,
                                                   (atlas[0],shift@atlas[1]))
                if finished is not None:
                    fixed,checked = finished
                    repairs += checked['repaired']
            checked['repaired'] = repairs
            final_atlas = None
            if atlas is not None:
                shift = np.eye(3)
                shift[0,2] = sum(x['pixels'] for x in repairs if x['side']=='left')
                shift[1,2] = sum(x['pixels'] for x in repairs if x['side']=='top')
                final_atlas = atlas[0],shift@atlas[1]
            frames = checked['booklet_source_frames']
            return finish_booklet_output(path,fixed,scans,checked,frames,ppm,final_atlas,changed=True)
    for section in review['findings']:
        fixed = corner_matte(image, section, measurements.get(section['side']), ppm)
        if fixed is None:
            continue
        cv.setRNGSeed(1)
        measured = (inspect_booklet_edges(fixed,scans,source_frames,ppm) if source_frames
                    else observations(fixed,scans,ppm)[0])
        if measured is None:
            continue
        checked = assessment(measured, ppm)
        # A tiny corner matte cannot invalidate an independently measured
        # flank in the middle of the same side. Recheck that flank against
        # the same TIFF evidence and leave every corner in the new audit.
        flanks = [gap for gap in checked['unmeasured'] if gap['span_px'][0] >= 2.4 * ppm
                  and checked['side_lengths'][gap['side']]-gap['span_px'][1] >= 2.4 * ppm]
        if faces and flanks:
            same_face = corroborate_booklet_audit(dict(checked,unmeasured=flanks),faces,ppm)
            checked['unmeasured'] = [gap for gap in checked['unmeasured']
                                     if gap not in flanks or gap in same_face['unmeasured']]
        # Never exchange a confirmed bit of backing for another suspect
        # edge or an unmeasured corner. The original PNG is still on disk.
        if any(f['side'] == section['side'] and f['kind'] == 'retained_backing'
               for f in checked['findings']):
            continue
        prior_types = {(f['side'],f['kind']) for f in audit.get('findings', ())}
        if (any((f['side'],f['kind']) not in prior_types for f in checked['findings'])
                or {f['side'] for f in checked['unmeasured']} - {f['side'] for f in audit.get('unmeasured', ())}):
            continue
        save(Path(path), fixed, opaque=False)
        # Only the independently checked corner changed. All other
        # findings and their previously verified sections still apply.
        findings = [f for f in review['findings'] if f != section]
        status = ('conflict' if any(not f.get('within_tolerance') for f in findings)
                  else 'unmeasured' if review['unmeasured'] else 'verified')
        return dict(review, status=status, findings=findings, repaired=[section],
                    size_mm=[round(size/ppm,1) for size in image.shape[1::-1]])
    if review['status']=='conflict' and atlas is not None:
        recovered = finish_booklet_recovery(image,scans,review,source_frames,ppm,atlas)
        if recovered is not None:
            fixed,checked = recovered
            repairs = checked['repaired']
            shift = np.eye(3)
            shift[0,2] = sum(x['pixels'] for x in repairs if x['side']=='left')
            shift[1,2] = sum(x['pixels'] for x in repairs if x['side']=='top')
            return finish_booklet_output(path,fixed,scans,checked,checked['booklet_source_frames'],ppm,
                                         (atlas[0],shift@atlas[1]),changed=True)
    if review['status']!='verified':
        return finish_booklet_output(path,image,scans,review,source_frames,ppm,atlas)
    return review
