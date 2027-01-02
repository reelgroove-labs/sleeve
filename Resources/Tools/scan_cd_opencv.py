"""Call the Codex crop routines on unmodified scan pixels (CD route only)."""
import struct

import cv2
import numpy as np


SEPARATE_MAXI = ' (source-fitted separate scan)'


def crop(path, part, fmt, dpi, *, separate_maxi=True):
    if not dpi or not fmt.startswith('cd'):
        return None
    disc = part in ('cd', 'cd1', 'cd2')
    card = fmt == 'cd-cardsleeve' and part in ('front', 'back', 'insert')
    maxi = fmt in ('cd', 'cd-maxi', 'cd-maxi-inside', 'cd-slimjewel') and part in ('front', 'insert')
    maxi_reverse = fmt in ('cd', 'cd-maxi', 'cd-slimjewel') and part in ('inside_01', 'inside_02')
    jewel = fmt in ('cd', 'cd-slimjewel') and (
        part in ('front', 'insert', 'back', 'inlay', 'booklet') or part.startswith('booklet_')
    )
    foldout = fmt == 'cd-foldout' and part == 'outside'
    loose_print = part == 'extra' or part.startswith('extra_')
    if not (disc or card or maxi or maxi_reverse or jewel or foldout or loose_print):
        return None
    source = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if (jewel and source is not None and source.ndim == 3
            and source.shape[2] == 4 and source.dtype in (np.uint8, np.uint16)):
        alpha = source[:, :, 3]
        opaque = np.iinfo(source.dtype).max
        if alpha.min() == opaque:
            source = cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        elif (part in ('back', 'inlay') and min(alpha.shape) > 8
              and alpha[2:-2, 2:-2].min() == opaque):
            # Photo editors can leave a few transparent pixels at the scan
            # frame. Use a confirmed full tray outline only when the cubic
            # sampling footprint stays clear of that frame.
            from jewelcase_uitsnijden import crop_tight_jewel_paper
            tray = crop_tight_jewel_paper(cv2.cvtColor(source, cv2.COLOR_BGRA2BGR), dpi, part,
                                         frame_guard=4)
            if tray is not None:
                image, notes = tray
                return image, 'jewelcase paper', notes
    if source is None or source.ndim != 3 or source.shape[2] != 3 or source.dtype not in (np.uint8, np.uint16):
        return None
    if loose_print:
        from jewelcase_uitsnijden import coarse_corners, paper_geometry, rectangle

        # A regular rectangular extra may have a narrow printed carrier around
        # the label. Follow the measured outside of the entire piece.
        a, b = sorted(pixels * 25.4 / dpi for pixels in source.shape[:2])
        if not (70 <= a <= 106 and 100 <= b <= 160):
            return None
        coarse = coarse_corners(source)
        width, height, _ = rectangle(coarse)
        short, long = sorted((width * 25.4 / dpi, height * 25.4 / dpi))
        if not (55 <= short <= 100 and 85 <= long <= 155):
            return None
        frame = np.array([source.shape[1]-1, source.shape[0]-1])
        if np.min(np.minimum(coarse, frame-coarse)) < 1.8*dpi/25.4:
            return None
        matrix, size, _ = paper_geometry(source, dpi, .08, coarse=coarse)
        return cv2.warpPerspective(source, matrix, size, flags=cv2.INTER_CUBIC), 'extra paper (four measured outer edges)'
    if maxi_reverse:
        outside = 'front' if part == 'inside_01' else 'insert'
        matched = crop_compact_coloured_maxi(source, outside, dpi, preserve_dark_print=True)
        if matched is None:
            return None
        upright = cv2.rotate(matched, cv2.ROTATE_180)
        from scan_loose_maxi_geometry import crop_to_measured_edges
        try:
            measured, edge_facts = crop_to_measured_edges(source, upright, dpi, mixed_backing=False,
                                                         protect_bottom_print=True)
            if edge_facts['edges']['bottom'].get('bottom_print_protected'):
                return measured, 'maxi reverse panel (source-fitted coloured backing)', [], edge_facts
            return measured, 'maxi reverse panel (source-fitted coloured backing)'
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return upright, 'maxi reverse panel (measured coloured backing)', [
                'the full-resolution paper edges of the reverse panel could not all be confirmed']
    if foldout:
        image = crop_dark_maxi(source, dpi, folded=True)
        if image is not None:
            return image, 'folded paper outside'
        return None
    if disc:
        import cd_uitsnijden
        spindle = {}
        try:
            image = cd_uitsnijden.crop_disc(source, dpi, hole_audit=spindle)[0]
        except ValueError:
            image = cd_uitsnijden.dark_print_on_light_backing(source, dpi, hole_audit=spindle)
            if image is None:
                raise
            return image, 'disc', [], spindle
        if all(111 <= pixels * 25.4 / dpi <= 123 for pixels in image.shape[:2]):
            if spindle:
                notes = []
                if spindle['status'] == 'conflict':
                    notes.append('the CD centre hole disagrees with a second measurement of the spindle wall')
                return image, 'disc', notes, spindle
            return image, 'disc'
    elif card:
        import kartonnen_single
        notes = []
        image = kartonnen_single.crop_card(source, dpi, .5, notes=notes)[0]
        if 115 <= image.shape[1] * 25.4 / dpi <= 132:
            return (image, 'cardsleeve', notes) if notes else (image, 'cardsleeve')
    else:
        if maxi:
            if separate_maxi:
                from scan_loose_maxi import crop as crop_separate_maxi
                separate = crop_separate_maxi(source, part, dpi)
                if separate is not None:
                    image, evidence = separate
                    return image, f'maxi {part}'+SEPARATE_MAXI, [], evidence
            try:
                result = crop_maxi(source, part, dpi, compact=fmt in ('cd-maxi', 'cd-maxi-inside'))
            except ValueError:
                if not jewel:
                    raise
            else:
                if result is not None:
                    return result
        if jewel:
            from jewelcase_uitsnijden import crop_paper_with_edge_check, crop_tight_jewel_paper, crop_tight_tray_card
            try:
                image, notes = crop_paper_with_edge_check(source, dpi, .5)
                # The standard booklet starts at 117 mm. Allow the 1 mm total
                # inset and 1 mm of tolerance, but review smaller front panels.
                if (part == 'front' or part == 'booklet' or part.startswith('booklet_')) and min(image.shape[:2]) * 25.4 / dpi < 115:
                    notes.append('the cut is shorter than 115 mm on one side; check whether it follows the print instead of the paper')
                return (image, 'jewelcase paper', notes) if notes else (image, 'jewelcase paper')
            except ValueError:
                tight = crop_tight_jewel_paper(source, dpi, part)
                if tight is not None:
                    image, notes = tight
                    return image, 'jewelcase paper', notes
                tray = crop_tight_tray_card(source, dpi) if part == 'back' else None
                if tray is not None:
                    image, uncertain = tray
                    return image, 'jewelcase paper', ([
                        'a tray-card edge reaches the scan boundary or could not be confirmed; the spine area was retained'
                    ] if uncertain else [])
    return None


def crop_maxi(source, part, dpi, *, compact=False):
    # Confirm the packaging geometrically before using the maxi crop.
    dark = crop_dark_maxi(source, dpi)
    if dark is not None:
        return dark, f'maxi {part} (dark scanner background)'
    if compact:
        confirmed = crop_compact_coloured_maxi(source, part, dpi, with_geometry=True)
        if confirmed is not None:
            image, geometry = confirmed
            return image, f'maxi {part} (measured coloured backing)', [], geometry
    if part == 'front':
        import hoesje_uitsnijden
        image = hoesje_uitsnijden.crop_cover(source, dpi, maxi_front=True)[0]
        kind = 'maxi front'
        width, height = (149, 173), (114, 129)
    else:
        import maxi_single_insert
        image = maxi_single_insert.crop_insert(source, dpi, .5)[0]
        kind = 'maxi insert'
        width, height = (123, 139), (113, 129)
    w, h = np.array(image.shape[1::-1])*25.4/dpi
    if width[0] <= w <= width[1] and height[0] <= h <= height[1]:
        return image, kind
    return None



def crop_compact_coloured_maxi(source, part, dpi, *, with_geometry=False, preserve_dark_print=False):
    """Use a corroborated, complete sheet outline before a generic paper crop."""
    from hoesje_uitsnijden import crop_cover, maxi_front_rotation
    from scan_cd_sheet import compact_maxi_outline

    height, width = source.shape[:2]
    long, short = sorted((width * 25.4 / dpi, height * 25.4 / dpi), reverse=True)
    full_scan = 175 <= short <= 225 and 250 <= long <= 310
    if not (124 <= long <= 190 and 115 <= short <= 155) and not full_scan:
        return None
    paper = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE) if width > height else source
    height, width = paper.shape[:2]
    scale = min(1., 1280 / height)
    preview = cv2.resize(paper, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    if preview.dtype != np.uint8:
        preview = np.rint(preview.astype(np.float32) * (255 / np.iinfo(preview.dtype).max)).astype(np.uint8)
    preview_ppm = dpi * scale / 25.4
    measured = compact_maxi_outline(preview, preview_ppm, preserve_dark_print=preserve_dark_print)
    joined_print = False
    if measured is None and full_scan:
        # Ignore the glass margin only when a complete card is still visible.
        measured = compact_maxi_outline(preview, preview_ppm,
                                        frame_inset=round(14 * preview_ppm),
                                        preserve_dark_print=preserve_dark_print)
    if measured is None and not full_scan:
        measured = compact_maxi_outline(preview, preview_ppm, joined_print=True)
        joined_print = measured is not None
    if measured is None or measured[0] != part:
        return None
    _, _, contour = measured
    mask = np.zeros(preview.shape[:2], np.uint8)
    cv2.fillPoly(mask, [contour], 255)
    if full_scan:
        x, y, width, height = cv2.boundingRect(contour)
        mask = mask[y:y+height, x:x+width]
    try:
        rotation = maxi_front_rotation(mask)
        if part == 'insert':
            rotation = (rotation + 180) % 360
        points = cv2.approxPolyDP(contour, max(.6, dpi * scale / 25.4 * .12), True).reshape(-1, 2)
        guide = dict(contour=points / (np.array(preview.shape[1::-1]) - 1), rotatie=rotation,
                     maxi_inkepingen='links' if part == 'front' else 'rechts',
                     measured_print_gaps=joined_print)
        cut, _, _, to_source = crop_cover(paper, dpi, guide=guide, source_geometry=True)
        cut, native_shoulders = compact_maxi_shoulders(paper, cut, to_source, part, dpi / 25.4,
                                                      joined_print=joined_print)
        use_chroma = bool(native_shoulders) or preserve_dark_print
        with_flap = recover_compact_maxi_edge(paper, cut, to_source, part, dpi / 25.4,
                                             notched=True, use_chroma=use_chroma)
        if part == 'front':
            to_source = to_source @ np.float64([[1, 0, cut.shape[1]-with_flap.shape[1]],
                                                 [0, 1, 0], [0, 0, 1]])
        result = recover_compact_maxi_edge(paper, with_flap, to_source, part, dpi / 25.4,
                                          use_chroma=use_chroma)
        geometry = {'flap_extension': with_flap.shape[1]-cut.shape[1],
                    'flap_side': 'left' if part == 'front' else 'right', 'size': result.shape[:2],
                    'native_shoulders': native_shoulders}
        return (result, geometry) if with_geometry else result
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return None


def recover_compact_maxi_edge(source, cut, to_source, part, ppm, *, notched=False, use_chroma=False):
    """Recover a measured short edge while preserving the die-cut silhouette."""
    return _compact_short_edge(source, cut, to_source, part, ppm, notched=notched, chroma=use_chroma)


def _compact_short_edge(source, cut, to_source, part, ppm, *, notched=False, chroma=False):
    from scan_final_check import quarter_turn_matrix
    from scan_maxi_final import paper_transition

    quarter = 1 if (part == 'front') != notched else 3
    oriented = np.rot90(cut, quarter)
    height, width = oriented.shape[:2]
    reach = round(3.0*ppm)
    depth = round(1.0*ppm)
    mapping = to_source @ quarter_turn_matrix(oriented.shape, quarter*90)
    offset = np.float64([[1, 0, 0], [0, 1, -reach], [0, 0, 1]])
    mapping = mapping @ offset
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [width-1, 0],
                                                   [width-1, reach+depth-1], [0, reach+depth-1]]]), mapping)[0]
    if not np.isfinite(corners).all() or np.any(corners.min(axis=0) < 1):
        return cut
    if np.any(corners.max(axis=0) >= np.array(source.shape[1::-1])-1):
        return cut
    strip = cv2.warpPerspective(source, mapping, (width, reach+depth),
                                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    maximum = np.iinfo(strip.dtype).max
    preview = cv2.convertScaleAbs(strip, alpha=255/maximum)
    lab = cv2.cvtColor(preview, cv2.COLOR_BGR2LAB).astype(np.float32)
    segment_edges = np.rint(np.linspace(.025*width, .975*width, 25)).astype(int)
    points = []
    backing = []
    for left, right in zip(segment_edges[:-1], segment_edges[1:]):
        profile = np.median(lab[:, left:right], axis=1)
        colour = np.median(profile[:round(.35*ppm), 1:], axis=0)
        if np.linalg.norm(colour-128) < 12:
            continue
        # A cast shadow changes brightness before the backing colour
        # disappears. Use the chroma transition when it is also abrupt.
        limits = (paper_transition(profile[:, 1:], ppm, minimum_contrast=7.) if chroma
                  else paper_transition(profile, ppm))
        minimum = -.65 if chroma else .55
        if limits is not None and minimum*ppm <= reach-limits[1] <= 2.45*ppm:
            points.append(((left+right-1)/2, limits[1]-reach))
            backing.append(colour)
    if len(points) < 20 or np.max(np.linalg.norm(backing-np.median(backing, axis=0), axis=1)) > 5:
        return cut
    x, y = np.asarray(points).T
    if x.min() > .13*width or x.max() < .87*width:
        return cut
    slope, intercept = np.polyfit(x, y, 1)
    error = y - (slope*x + intercept)
    if abs(slope*width) > .85*ppm or np.quantile(abs(error), .90) > .19*ppm:
        return cut
    # Stay just inside the measured paper. Fit one line, independent of
    # print texture, and keep the already rendered pixels and both notches.
    line = slope*np.arange(width) + intercept + max(0, np.quantile(error, .95)) + .18*ppm
    if line.min() >= .12*ppm and chroma:
        # The continuous backing persists inside the old frame. Mask just
        # that strip, using the same straight measurement as for recovery.
        stop = int(np.ceil(line.max())) + 1
        alpha = np.rint(np.clip(np.arange(stop)[:, None]+.5-line, 0, 1)*maximum).astype(cut.dtype)
        trimmed = oriented.copy()
        np.minimum(trimmed[:stop, :, 3], alpha, out=trimmed[:stop, :, 3])
        first = int(np.floor(line.min()))
        return np.rot90(trimmed[first:], -quarter).copy()
    if line.max() > -.25*ppm:
        return cut
    band = lab[:reach]
    y = np.arange(-reach, 0)[:, None]
    retained_print = (y >= line + .18*ppm) & (y < -.12*ppm)
    printed = (band[:, :, 0] < 195) | (np.linalg.norm(band[:, :, 1:]-128, axis=2) > 20)
    if notched:
        # Pale stock around flap text or a barcode belongs to the paper.
        # Require nearby dark print and two confirmed, level notch ledges
        # before carrying that margin back to the measured outer edge.
        inner = oriented[:round(1.5*ppm)]
        alpha = inner[:, :, 3] > maximum/2
        dark = np.mean(inner[:, :, :3], axis=2) < (180*maximum/255)
        if np.mean(dark & alpha) < .10 or not .86 < alpha[0].mean() < .99:
            return cut
        if not np.all(alpha == alpha[0]):
            return cut
    elif not retained_print.any() or np.mean(printed[retained_print]) < .20:
        return cut
    first = int(np.ceil(-line.min()))
    rows = np.arange(-first, 0)[:, None]
    alpha = np.rint(np.clip(rows + .5-line, 0, 1)*maximum).astype(cut.dtype)
    if notched:
        np.minimum(alpha, oriented[0, :, 3], out=alpha)
    recovered = np.dstack((strip[reach-first:reach], alpha))
    return np.rot90(np.concatenate((recovered, oriented), axis=0), -quarter).copy()


def straight_compact_shoulder(columns, old, measured, first, last, margins, ppm):
    """Keep the established ledges and use the measured diagonal between them."""
    center = (columns >= first + .20*(last-first)) & (columns <= last - .20*(last-first))
    if center.sum() < .80*ppm:
        return None
    slope, intercept = np.polyfit(columns[center], measured[center], 1)
    diagonal = slope*columns + intercept
    if slope >= -.20 or np.quantile(abs(diagonal[center]-measured[center]), .90) > .035*ppm:
        return None
    left = columns < first - 1.3*ppm
    right = columns > last + 1.3*ppm
    if min(left.sum(), right.sum()) < .50*ppm:
        return None
    high, low = (np.median(old[side]) for side in (left, right))
    ledge_change = max(np.max(abs(old[left]-high)), np.max(abs(old[right]-low)))
    wobble = ledge_change > .03*ppm
    if wobble:
        # Refuse to flatten a physical feature. A short wobble in the
        # existing cut may be replaced if the raw ledges are both straight.
        source_error = max(np.quantile(abs(measured[s]-np.median(measured[s])), .90)
                           for s in (left, right))
        if ledge_change > .15*ppm or source_error > .075*ppm:
            return None
    proposal = np.clip(diagonal + np.mean(margins), low, high)
    if (np.max(abs(proposal-old)) > .45*ppm
            or np.min(proposal-measured) < .25*ppm
            or proposal[left][-1] != high or proposal[right][0] != low):
        return None
    if wobble:
        taper = np.clip(np.minimum(columns-columns[0], columns[-1]-columns) / (.7*ppm), 0, 1)
        proposal = old + (proposal-old)*taper
    else:
        proposal[left | right] = old[left | right]
    return proposal


def compact_shoulder_samples(source, matrix, columns, old, ppm, maximum, *, use_lightness=False):
    """Measure a coloured-backing transition at native resolution."""
    from scan_maxi_final import paper_transition

    outer = int(np.floor(old.min()-2*ppm))
    height = int(np.ceil(old.max()-outer+ppm))
    matrix = matrix @ np.float64([[1, 0, columns[0]], [0, 1, outer], [0, 0, 1]])
    edges = cv2.perspectiveTransform(np.float32([[[0, 0], [len(columns)-1, 0],
          [len(columns)-1, height-1], [0, height-1]]]), matrix)[0]
    if (not np.isfinite(edges).all() or np.any(edges.min(axis=0) < 1)
            or np.any(edges.max(axis=0) >= np.array(source.shape[1::-1])-1)):
        return None
    raw = cv2.warpPerspective(source, matrix, (len(columns), height),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    lab = cv2.cvtColor(cv2.convertScaleAbs(raw, alpha=255/maximum), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0,0), max(.65, .075*ppm))
    if np.linalg.norm(np.median(lab[:max(2, round(.35*ppm)), :, 1:], axis=(0,1))-128) < 12:
        return None
    samples = []
    for j in range(len(columns)):
        profile = lab[:, j] * [.65, 1., 1.] if use_lightness else lab[:, j, 1:]
        transition = paper_transition(profile, ppm, minimum_contrast=7.)
        if transition is not None:
            measured = transition[1]+outer
            if -.12*ppm <= old[j]-measured <= 1.65*ppm:
                samples.append((j, measured))
    support, gap = (.65, .68) if use_lightness else (.85, .42)
    if len(samples) < support*len(columns):
        return None
    x, y = np.asarray(samples).T
    if np.max(np.diff(np.r_[0, x, len(columns)-1])) > gap*ppm:
        return None
    measured = np.interp(np.arange(len(columns)), x, y)
    measured = cv2.GaussianBlur(measured[None], (0,0), .095*ppm,
                                borderType=cv2.BORDER_REPLICATE)[0]
    return measured, raw, outer


def apply_compact_edge(view, columns, old, delta, raw, outer, maximum):
    from scan_maxi_geometry import write_shoulder_alpha

    # Fill newly visible pixels from the registered raw scan.
    for j, col in enumerate(columns):
        a = max(0, int(np.floor(old[j]+delta[j])))
        b = min(view.shape[0], int(np.ceil(old[j])))
        if a < b:
            view[a:b, col, :3] = raw[a-outer:b-outer, j]
    write_shoulder_alpha(view[:,:,3], columns, old, old+delta, maximum)


def straighten_compact_tip(source, view, matrix, depth, ppm, maximum):
    """Straighten the outer flap bevel only when the raw scan resolves it."""
    from scan_cd_notches import bevel_fit

    columns = np.arange(round(9*ppm))
    old = depth[columns]
    if abs(np.median(old[:round(ppm)])-np.median(old[-round(ppm):])) < .45*ppm:
        return
    sampled = compact_shoulder_samples(source, matrix, columns, old, ppm, maximum)
    if sampled is None:
        return
    measured, raw, outer = sampled
    ledge = columns >= 7*ppm
    source_level = np.median(measured[ledge])
    cut_level = np.median(old[ledge])
    raised = measured-source_level
    on_bevel = raised > .24*ppm
    bevel = bevel_fit(columns[on_bevel]/ppm, raised[on_bevel]/ppm, 0.)
    if bevel is None or columns[on_bevel].min() > .35*ppm:
        return
    model = np.maximum(0., np.polyval(bevel, columns/ppm)*ppm)
    proposal = cut_level + model
    # A misplaced corner can move farther than a local wobble. Require a
    # close fit along the measured bevel and its ledge before moving it.
    if (np.max(abs(model-raised)) > .07*ppm
            or np.min(proposal-measured) < .20*ppm
            or np.max(abs(proposal-old)) > .70*ppm
            or np.max(abs(old[ledge]-cut_level)) > .035*ppm
            or model[np.flatnonzero(ledge)[0]] > 0):
        return
    proposal[ledge] = old[ledge]
    apply_compact_edge(view, columns, old, proposal-old, raw, outer, maximum)


def repair_joined_shoulder(source, view, matrix, depth, interval, ppm, maximum):
    """Rebuild a false ledge from a fitted source transition."""
    from scan_maxi_geometry import fit_weak_shoulder

    left, first, last, right = interval
    columns = np.arange(left, right+1)
    old = depth[columns]
    samples = compact_shoulder_samples(source, matrix, columns, old, ppm, maximum,
                                       use_lightness=True)
    if samples is None:
        return False
    measured, raw, outer = samples
    fit = fit_weak_shoulder(columns[::2], measured[::2], interval, ppm)
    if fit is None:
        return False
    _, residual, (start, end) = fit
    if np.quantile(abs(residual), .90) > .14*ppm:
        return False
    before = columns < start - .8*ppm
    after = columns > end + .8*ppm
    if min(before.sum(), after.sum()) < ppm:
        return False
    high, low = (np.median(old[s]) for s in (before, after))
    line = np.interp(columns, [start, end], [high, low])
    if (np.max(abs(line-old)) > 1.5*ppm
            or np.min(line-measured) < .20*ppm):
        return False
    taper = np.clip(np.minimum(columns-left, right-columns)/(.60*ppm), 0, 1)
    apply_compact_edge(view, columns, old, (line-old)*taper, raw, outer, maximum)
    return True


def compact_maxi_shoulders(source, cut, to_source, part, ppm, *, joined_print=False):
    """Use a native backing transition to preserve the measured corner rounding."""
    from scan_final_check import quarter_turn_matrix
    from scan_maxi_geometry import candidate_shoulder, edge_depth

    result = cut.copy()
    maximum = np.iinfo(cut.dtype).max
    confirmed = []
    opposite = None
    for turn in (0, 2):
        view = np.rot90(result, turn)
        matrix = to_source @ quarter_turn_matrix(view.shape, turn*90)
        if (part == 'insert') != bool(turn):
            view = view[:, ::-1]
            matrix = matrix @ np.float64([[-1, 0, view.shape[1]-1], [0, 1, 0], [0, 0, 1]])
        depth = edge_depth(view[:round(8*ppm), :, 3], maximum)
        interval = candidate_shoulder(depth, ppm)
        if joined_print and part == 'front':
            if interval is not None:
                opposite = interval
            if opposite is not None and repair_joined_shoulder(source, view, matrix, depth, opposite, ppm, maximum):
                confirmed.append('top' if turn == 0 else 'bottom')
            continue
        if interval is None:
            continue
        left, first, last, right = interval
        if part == 'front':
            # Include the straight ledge before the shoulder, where a
            # threshold crossing can leave a step outside the diagonal.
            left = max(0, left - round(4*ppm))
        columns = np.arange(left, right+1)
        old = depth[columns]
        measured_edge = compact_shoulder_samples(source, matrix, columns, old, ppm, maximum)
        if measured_edge is None:
            continue
        measured, raw, outer = measured_edge
        near = columns < first-.45*ppm
        far = columns > last+.45*ppm
        margins = [float(np.median((old-measured)[section])) for section in (near, far)]
        if min(margins) < .08*ppm or max(margins) > 1.2*ppm:
            continue
        inset = np.interp(columns, [first,last], margins)
        proposal = np.maximum(0, measured+inset)
        taper = np.minimum(np.clip((columns-left)/ppm,0,1), np.clip((right-columns)/ppm,0,1))
        delta = (proposal-old)*taper
        if not .09*ppm <= np.max(abs(delta)) <= .52*ppm:
            continue
        # Keep the long ledges from acquiring fluctuations in backing or
        # ink. Bring in the source curve smoothly through each shoulder.
        smooth = cv2.GaussianBlur(measured[None], (0,0), .18*ppm)[0]
        sloped = columns[(np.gradient(smooth) < -.20) &
                         (columns >= first-.8*ppm) & (columns <= last+.8*ppm)]
        if len(sloped) >= .60*ppm:
            a, b = sloped[[0,-1]]
            ramp = .55*ppm
            entry = np.clip((columns-a+ramp)/(2*ramp),0,1)
            leave = np.clip((b+ramp-columns)/(2*ramp),0,1)
            entry = entry*entry*(3-2*entry)
            leave = leave*leave*(3-2*leave)
            focused = delta*entry*leave
            if np.max(abs(focused)) >= .07*ppm:
                delta = focused
        if part == 'front':
            straight = straight_compact_shoulder(columns, old, measured, first, last, margins, ppm)
            if straight is not None:
                delta = straight-old
        apply_compact_edge(view, columns, old, delta, raw, outer, maximum)
        if part == 'front':
            straighten_compact_tip(source, view, matrix, depth, ppm, maximum)
        confirmed.append('top' if turn == 0 else 'bottom')
    usable = bool(confirmed) if joined_print else len(confirmed) == 2
    return (result, confirmed) if usable else (cut, [])


def source_fold_joint(gray, inverse, x, cut, side, left, right, y_bounds, ppm):
    """Fit the short join only where two paper levels and a crease agree."""
    offsets = np.arange(-round(ppm), round(1.3*ppm)+1, dtype=np.float32)
    xx = np.broadcast_to(x, (len(offsets), len(x)))
    yy = cut + side * offsets[:, None]
    def sample(xx, yy):
        sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
        sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
        return cv2.remap(gray, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    band = sample(xx, yy)
    # Paper followed by dark scanner backing, seen directly in the raw scan.
    crossings = ((band[2:-4] > 65) & (band[:-6] > 90) &
                 (band[3:-3] <= 65) & (band[5:-1] < 55) & (band[6:] < 55))
    valid = crossings.any(axis=0)
    if valid.mean() < .90:
        return None
    depth = cut + side*(offsets[2:-4][crossings.argmax(axis=0)] + .5)
    ends = max(3, round(ppm))
    levels = []
    for line, section in ((left, slice(ends//2, 2*ends)), (right, slice(-2*ends, -ends//2))):
        good = valid[section]
        if good.mean() < .85:
            return None
        dist = (depth - line)[section][good]
        margin = np.median(dist)
        if not .1*ppm <= side*margin <= .8*ppm or np.percentile(abs(dist-margin), 85) > .12*ppm:
            return None
        levels.append(line + margin)
    height = levels[1] - levels[0]
    if np.min(abs(height)) < .20*ppm or np.max(abs(height)) > 1.4*ppm or np.ptp(height) > .12*ppm:
        return None
    fraction = (depth - levels[0])/height
    # Fit a two-level change point, then require close support on each side.
    loss = np.clip(fraction, 0., 1.)
    cost = np.cumsum(np.where(valid, loss, 0)) + np.cumsum(np.where(valid, 1-loss, 0)[::-1])[::-1]
    k = int(np.argmin(cost))
    if k < ends or len(x)-k <= ends:
        return None
    half = max(2, round(.46*ppm))
    # Use local plateaus to distinguish a short fold join from a long bevel.
    # The paper can drift slightly between the old endpoints and the crease.
    for i, section in enumerate((slice(max(0,k-2*ends), k-half),
                                 slice(k+half, min(len(x),k+2*ends)))):
        good = valid[section]
        if good.mean() < .8:
            return None
        delta = (depth - levels[i])[section][good]
        if abs(np.median(delta)) > .2*ppm:
            return None
        levels[i] = levels[i] + np.median(delta)
    height = levels[1] - levels[0]
    if np.min(abs(height)) < .20*ppm or np.max(abs(height)) > 1.4*ppm:
        return None
    fraction = (depth - levels[0])/height
    for section, level in ((slice(k-ends,k-half), 0), (slice(k+half,k+ends), 1)):
        sel = valid[section]
        if sel.mean() < .8 or np.percentile(abs(fraction[section][sel]-level), 80) > .25:
            return None
    # A true fold leaves a narrow trough through the sheet at this change.
    # Allow sub-millimetre drift of the crease from one end to the other.
    ys = np.linspace(y_bounds[0] + 3*ppm, y_bounds[1] - 3*ppm, 29)[:, None]
    xs = x[k] + np.arange(-round(2*ppm), round(2*ppm)+1)[None, :]
    strip = sample(np.broadcast_to(xs, (len(ys),xs.shape[1])), np.broadcast_to(ys, (len(ys),xs.shape[1]))).astype(float)
    flank = max(2, round(.40*ppm))
    trough = np.minimum(strip[:, :-2*flank], strip[:, 2*flank:]) - strip[:, flank:-flank]
    # The crease and the outline may meet on opposite edges of a rounded fold lip.
    near = abs(xs[0,flank:-flank] - x[k]) <= .55*ppm
    supported = np.max(trough[:,near], axis=1) >= 9
    if min(np.mean(t) for t in np.array_split(supported, 3)) < .60:
        return None
    close = np.arange(k-ends,k+ends)
    a = close[(valid[close]) & (fraction[close] <= .20)]
    b = close[(valid[close]) & (fraction[close] >= .80)]
    if not len(a) or not len(b):
        return None
    begin, end = a[-1], b[0]
    if begin >= end or x[end] - x[begin] > .85*ppm:
        return None
    # Never carry the cut beyond the original paper on the rising face.
    candidate = np.where(x < x[begin], left, np.where(x > x[end], right,
                         np.interp(x, (x[begin], x[end]), (left[begin], right[end]))))
    recovered = side*(candidate-cut) > .25
    if np.any((side*(depth-candidate))[valid & recovered] < 0):
        return None
    return ((x[begin], left[begin]), (x[end], right[end]))


def refit_folded_joints(small, polygon, scale, pose, ppm):
    """Keep long faces straight and preserve a measured change at a fold."""
    points = polygon.astype(float)*scale
    bounds = points[:,1].min(), points[:,1].max()
    inverse = cv2.invertAffineTransform(pose)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    additions = {}
    for i, p in enumerate(points):
        q = points[(i+1) % len(points)]
        previous, after = points[i-1], points[(i+2) % len(points)]
        reverse = q[0] < p[0]
        if reverse:
            previous, p, q, after = after, q, p, previous
        dx, dy = q - p
        if not (2*ppm < dx < 18*ppm and .18*ppm <= abs(dy) <= 1.5*ppm):
            continue
        if min(p[0]-previous[0], after[0]-q[0]) < 2*ppm:
            continue
        slopes = (p[1]-previous[1])/(p[0]-previous[0]), (after[1]-q[1])/(after[0]-q[0])
        if max(map(abs, slopes)) > .035:
            continue
        side = 1 if p[1] > np.mean(bounds) else -1
        if abs(p[1]-bounds[int(side>0)]) > 3*ppm:
            continue
        x = np.arange(np.floor(p[0]-ppm), np.ceil(q[0]+ppm)+1)
        left = p[1] + slopes[0]*(x-p[0])
        right = q[1] + slopes[1]*(x-q[0])
        cut = np.where(x<p[0], left, np.where(x>q[0], right, np.interp(x,(p[0],q[0]),(p[1],q[1]))))
        joint = source_fold_joint(gray, inverse, x, cut, side, left, right, bounds, ppm)
        if joint and p[0] < joint[0][0] < joint[1][0] < q[0]:
            additions[i] = np.asarray(joint[::-1] if reverse else joint) / scale
    if not additions:
        return polygon
    return np.concatenate([np.vstack((pt, additions[i])) if i in additions else pt[None,:]
                           for i, pt in enumerate(polygon)]).astype(polygon.dtype)


def crop_dark_maxi(source, dpi, *, folded=False):
    from scan_cd_sheet import foldout_outline, dark_maxi_outline, dark_maxi_profile

    ppm = dpi / 25.4
    height, width = source.shape[:2]
    long, short = sorted((width/ppm, height/ppm), reverse=True)
    long_range = (258, 330) if folded else (149, 180)
    if not (long_range[0] <= long <= long_range[1] and 113 <= short <= 150):
        return None
    scale = min(1., 15 / ppm)
    small = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if small.dtype == np.uint16:
        small = (small >> 8).astype(np.uint8)
    found = (foldout_outline if folded else dark_maxi_outline)(small, scale * ppm)
    if found is None:
        return None
    profiles = dark_maxi_profile(found, scale * ppm)
    if (np.abs(profiles) > .6).sum() < 8:
        return None
    _, contour, center, angle = found
    # Fit straight segments to the detected silhouette. The tolerance is
    # smaller than a physical notch and larger than paper grain and halftone.
    measured_ppm = scale * ppm
    outline = cv2.approxPolyDP(contour, .30 * measured_ppm, True)
    mask = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(mask, [outline], 255)
    inset = max(1, round(.34 * measured_ppm))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*inset+1, 2*inset+1)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(outer, max(.7, .12 * measured_ppm), True).astype(np.float32) / scale
    pose = cv2.getRotationMatrix2D(tuple(np.asarray(center) / scale), angle, 1)
    polygon = cv2.transform(polygon, pose).reshape(-1, 2)
    if folded:
        small_pose = cv2.getRotationMatrix2D(center, angle, 1)
        polygon = refit_folded_joints(small, polygon, scale, small_pose, measured_ppm)
    start = np.floor(polygon.min(axis=0)).astype(int)
    end = np.ceil(polygon.max(axis=0)).astype(int)
    size = tuple((end - start + 1).tolist())
    pose[:, 2] -= start
    pixels = cv2.warpAffine(source, pose, size, flags=cv2.INTER_CUBIC)
    alpha = np.zeros(pixels.shape[:2], np.uint8)
    points = np.rint((polygon - start) * 16).astype(np.int32)
    cv2.fillPoly(alpha, [points], 255, cv2.LINE_AA, shift=4)
    if pixels.dtype == np.uint16:
        alpha = alpha.astype(np.uint16) * 257
    result = cv2.cvtColor(pixels, cv2.COLOR_BGR2BGRA)
    result[..., 3] = alpha
    return result

def rotate_disc(image, clockwise):
    """Rotate once around the rendered disc, in premultiplied alpha."""
    mask = (image[:,:,3]>0).astype(np.uint8)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    (cx,cy), radius = cv2.minEnclosingCircle(max(contours,key=cv2.contourArea))
    size = int(np.ceil(2*radius))+4
    matrix = cv2.getRotationMatrix2D((cx,cy),-clockwise,1.)
    matrix[:,2] += (size/2-cx,size/2-cy)
    maximum = np.iinfo(image.dtype).max
    premultiplied = image.astype(np.float32)
    premultiplied[:,:,:3] *= premultiplied[:,:,3:]/maximum
    result = cv2.warpAffine(premultiplied,matrix,(size,size),flags=cv2.INTER_CUBIC,borderValue=(0,0,0,0))
    result = np.clip(result,0,maximum)
    alpha = result[:,:,3:]
    rgb = np.where(alpha>0,result[:,:,:3]*maximum/np.maximum(alpha,1e-3),0)
    return np.dstack((np.clip(rgb,0,maximum),alpha)).round().astype(image.dtype)


def write_png(path, image, dpi):
    """Keep 8/16-bit pixels and RGB under the transparent alpha mask."""
    from scan_icc import _chunk

    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError('Could not encode the scanned pixels')
    data = memoryview(encoded)
    ppm = round(dpi/.0254)
    with open(path, 'wb') as output:
        output.write(data[:33])
        output.write(_chunk(b'pHYs', struct.pack('>IIB', ppm, ppm, 1)))
        output.write(data[33:])
