"""Independent source measurements for parts of an outline with uncertain contrast."""

import cv2 as cv
import numpy as np

from kartonnen_single import fit_glass_card_edge
from scan_loose_maxi_geometry import measure_edge, paper_face_offsets, robust_line
from scan_paper_border import SIDES
from scan_paper_face import aligned_edge, measured_card_face, textured_shadow_boundary


def distributed(positions, supported, start, stop, ppm, *, fraction=.68):
    """Avoid confirming a long gap from good readings at its ends alone."""
    length = stop-start
    if length <= 0 or len(positions) < 8:
        return False
    breaks = np.linspace(start,stop,max(1,int(np.ceil(length/(6*ppm))))+1)
    bins = np.clip(np.digitize(positions,breaks[1:-1]),0,len(breaks)-2)
    total = np.bincount(bins,minlength=len(breaks)-1)
    good = np.bincount(bins,weights=supported,minlength=len(total))
    return bool(supported.mean() >= .80 and np.all(total>=4) and np.all(good>=fraction*total))


def corroborated_shadow_sections(shadow, colour, start, stop, ppm):
    """Confirm an otherwise measured side where colour fills isolated weak shadow readings."""
    x, texture, offsets = shadow
    columns, matches, outline = colour
    on_side = (x >= start) & (x <= stop)
    if stop <= start or on_side.sum() < 12 or texture[on_side].mean() < .80:
        return None
    boundaries = np.linspace(start,stop,int(np.ceil((stop-start)/(6*ppm)))+1)
    supported = [offsets[on_side & texture]]
    weak = 0
    checked = []
    for left,right in zip(boundaries,boundaries[1:]):
        samples = on_side & (x >= left) & (x < right if right < stop else x <= right)
        if samples.sum() < 4:
            return None
        fraction = texture[samples].mean()
        if fraction >= .68:
            continue
        if fraction < .50:
            return None
        weak += 1
        nearby = (columns >= left) & (columns <= right)
        agreed = nearby & matches
        texture_values = offsets[samples & texture]
        if agreed.sum() < 5 or agreed.sum() < .72*nearby.sum():
            return None
        colour_values = outline[agreed]
        # Two measurements of the same neighbourhood must identify the
        # same edge. An ink line and a cast shadow are not interchangeable.
        center = np.median(texture_values)
        if (abs(center-np.median(colour_values)) > .19*ppm
                or np.quantile(abs(colour_values-center),.90) > .27*ppm
                or np.ptp(texture_values) > .24*ppm):
            return None
        supported.append(colour_values)
        checked.append([int(round(left)),int(round(right))])
    if not weak or weak > max(1,(len(boundaries)-1)//4):
        return None
    values = np.concatenate(supported)/ppm
    return values, float(texture[on_side].mean()), checked


def short_shadow_section(shadow, start, stop, ppm):
    """Confirm a short warning inside a measured, continuous print-to-shadow boundary."""
    if not .65*ppm <= stop-start <= 5.5*ppm:
        return None
    x, supported, offsets = shadow
    close = supported & (offsets >= -.38*ppm) & (offsets <= .10*ppm)
    before = (x >= start-3*ppm) & (x < start)
    within = (x >= start) & (x <= stop)
    after = (x > stop) & (x <= stop+3*ppm)
    for section in (before, within, after):
        if section.sum() < 3 or close[section].mean() < .80:
            return None
    values = offsets[(before|within|after) & close]
    if np.ptp(values) > .18*ppm:
        return None
    return offsets[within & close]/ppm, float(close[within].mean())


def confirmed_short_shadow_raster(source, edge, turn, shadow, start, stop, ppm):
    """Resolve a local dark print boundary using fresh samples inside both flanks."""
    width = len(edge.depth)
    flank = round(1.5 * ppm)
    if not .65 * ppm <= stop - start <= 5.5 * ppm or not .07 * width < start - flank < stop + flank < .93 * width:
        return None
    x, valid, offsets = shadow
    flanks = ((x >= start - 3 * ppm) & (x < start), (x > stop) & (x <= stop + 3 * ppm))
    if any(part.sum() < 3 or valid[part].mean() < .80 for part in flanks):
        return None
    measured = valid & (flanks[0] | flanks[1])
    if np.ptp(offsets[measured]) > .12 * ppm:
        return None
    strip = aligned_edge(source, edge, turn, ppm)
    if strip is None:
        return None
    band, zero, cut = strip
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    texture = np.linalg.norm(np.diff(lab, n=2, axis=1), axis=2) / 3**.5
    px = lambda mm: max(1, round(mm * ppm))
    stations = np.arange(start - flank, stop + flank + 1, px(.24))
    centers = np.rint(zero + np.interp(stations, x[measured], offsets[measured])).astype(int)
    recovered = np.full(len(stations), np.nan)
    for index, (column, center) in enumerate(zip(stations, centers)):
        area = slice(column - px(.46), column + px(.46))
        detail = np.median(texture[:, area], axis=1)
        tone = np.median(lab[:, area, 0], axis=1)
        rows = np.arange(center - px(.26), center + px(.22) + 1)
        if rows[0] < px(.91) or rows[-1] + px(.31) >= len(tone):
            continue
        before = np.median(detail[rows[:, None] - np.arange(px(.07), px(.24) + 1)], axis=1)
        after = np.median(detail[rows[:, None] + np.arange(px(.08), px(.31) + 1)], axis=1)
        gain = after - before
        abrupt = (before <= 4.5) & (after >= 7) & (gain >= 1.6 * np.maximum(2., before))
        if not abrupt.any():
            continue
        response = gain - .35 * abs(rows - center)
        row = rows[np.argmax(np.where(abrupt, response, -np.inf))]
        trough = np.median(tone[row - px(.37):row - px(.19)])
        backing = np.median(tone[row - px(.91):row - px(.70)])
        printed = np.median(tone[row + px(.10):row + px(.29)])
        if backing - trough >= 23 and printed - trough >= 16:
            recovered[index] = row - zero + cut[column] - edge.depth[column]
    close = (recovered >= -.28 * ppm) & (recovered <= .08 * ppm)
    within = (stations >= start) & (stations <= stop)
    if any(part.sum() < 3 or close[part].mean() < .80
           for part in (stations < start, within, stations > stop)):
        return None
    if np.ptp(recovered[close]) > .23 * ppm:
        return None
    return recovered[within & close] / ppm, float(close[within].mean())


def independent_at(columns, sample_columns, offsets, ppm):
    if len(sample_columns)==0:
        return np.full(columns.shape,np.nan)
    after = np.minimum(np.searchsorted(sample_columns,columns),len(sample_columns)-1)
    before = np.maximum(0,after-1)
    closest = np.where(abs(sample_columns[after]-columns)<abs(sample_columns[before]-columns),after,before)
    return np.where(abs(sample_columns[closest]-columns)<=.30*ppm,offsets[closest],np.nan)


def colour_agreement(image, edge, source, turn, ppm):
    raw,covered,pad = source
    cut = np.pad(edge.depth.astype(float),pad,mode='edge')
    x, face, valid, gradient, strong = paper_face_offsets(raw,covered,turn,cut,pad,ppm)
    try:
        columns, measured, _ = measure_edge(raw,image[:,:,3],turn,pad,ppm,chromatic=True,source_coverage=covered)
    except ValueError:
        return x, np.zeros(len(x), bool), face
    chroma = independent_at(x,columns,measured-edge.depth[columns],ppm)
    acceptable = ((face>=-.77*ppm)&(face<=.14*ppm)
                  &(chroma>=-.77*ppm)&(chroma<=.14*ppm))
    agrees = acceptable & valid & strong & (abs(face-chroma)<=.34*ppm) & (abs(face-gradient)<=.27*ppm)
    # A strong ink transition on the paper can hide the sustained crossing.
    # In that case also compare the measured hue edge with the first
    # departure from the backing in the unprojected colour profile.
    try:
        columns, measured, _ = measure_edge(raw,image[:,:,3],turn,pad,ppm,first_contact=True,source_coverage=covered)
    except ValueError:
        return x, agrees, face
    outer = independent_at(x,columns,measured-edge.depth[columns],ppm)
    contact = ((outer>=-.69*ppm)&(outer<=.09*ppm)&(chroma>=-.53*ppm)
               &(chroma<=.14*ppm)&(abs(outer-chroma)<=.52*ppm))
    return x, agrees|contact, np.where(agrees,face,chroma)


def shadow_agreement(source, edge, turn, ppm):
    registered = aligned_edge(source,edge,turn,ppm)
    if registered is None:
        return np.array([]), np.array([],bool), np.array([])
    band, outside, _ = registered
    shadow = textured_shadow_boundary(band,ppm)
    if shadow is None:
        return np.array([]), np.array([],bool), np.array([])
    line, _ = shadow
    grey = cv.cvtColor(band,cv.COLOR_BGR2GRAY).astype(np.float32)
    roughness = abs(np.diff(grey,n=2,axis=1))
    width = grey.shape[1]
    half = max(3,round(.65*ppm))
    x = np.arange(round(2.2*ppm),width-round(2.2*ppm),max(2,round(.62*ppm)))
    offset = np.polyval(line,x)-outside
    ys = np.rint(offset+outside).astype(int)
    px = lambda mm: max(1,round(mm*ppm))
    eligible = (offset>=-.77*ppm)&(offset<=.11*ppm)&(ys>=px(1.45))&(ys+px(.45)<=len(grey))
    supported = np.zeros(len(x), bool)
    for index in np.flatnonzero(eligible):
        pos,y = x[index],ys[index]
        before = slice(y-px(.33), y-px(.09))
        after = slice(y+px(.17), y+px(.45))
        far = slice(y-px(1.45), y-px(1.1))
        if any(bounds.start>=bounds.stop for bounds in (before,after,far)):
            continue
        local = slice(pos-half,pos+half)
        near_shadow = np.median(grey[before,local])
        distant_backing = np.median(grey[far,local])
        texture_out = np.median(roughness[before,local])
        texture_in = np.median(roughness[after,local])
        supported[index] = (distant_backing-near_shadow>=17 and texture_out<=2.4
                            and texture_in>=2.6 and texture_in>=1.55*texture_out+.4)
    return x, supported, offset


def joined_paper_face(source, edge, turn, ppm, start, stop):
    """Bridge a short gap only between measured sections of the same edge."""
    if stop-start > 22*ppm:
        return None
    columns = edge.columns
    settled = edge.valid & (edge.offsets >= -.70*ppm) & (edge.offsets <= .12*ppm)
    for near in ((columns >= start - 2.6*ppm) & (columns < start),
                 (columns > stop) & (columns <= stop + 2.6*ppm)):
        if near.sum() < 7 or settled[near].mean() < .61:
            return None
    raw, covered, pad = source
    cut = np.pad(edge.depth.astype(float), pad, mode='edge')
    x, face, valid, peak, sharp = paper_face_offsets(raw, covered, turn, cut, pad, ppm)
    in_gap = (x >= start) & (x <= stop)
    supported = valid & sharp & (face >= -.64*ppm) & (face <= .075*ppm) & (abs(face-peak) <= .22*ppm)
    if not distributed(x[in_gap],supported[in_gap],start,stop,ppm):
        return None
    return face[in_gap & supported]/ppm, float(supported[in_gap].mean())


def printed_at_cut(source, edge, turn, ppm, issue):
    """Resolve tiny apparent backing patches when the paper's print raster is present at the cut."""
    a,b = issue['span_px']
    if b-a > .65*ppm or issue['depth_mm'] > .62 or not 2.2*ppm < a < b < len(edge.depth)-2.2*ppm:
        return False
    raw, covered, pad = source
    oriented, present = np.rot90(raw,turn), np.rot90(covered,turn)
    columns = np.arange(a-2,b+3)

    def roughness(start, stop):
        normal = np.arange(round(start*ppm),round(stop*ppm)+1)
        ys = edge.depth[columns][None,:]+pad+normal[:,None]
        xs = columns[None,:]+pad
        if not present[ys,xs].all():
            return None
        patch = oriented[ys,xs].astype(np.float32)
        return np.linalg.norm(np.diff(patch,n=2,axis=1),axis=2)/3**.5

    exterior = roughness(-1.35,-1.)
    lip = roughness(0.,.09)
    interior = roughness(.16,.33)
    if exterior is None or lip is None or interior is None:
        return False
    lip_texture = np.median(lip)
    exterior_noise = np.quantile(exterior, .75)
    smooth_exterior = (exterior_noise <= 3.2 or
                       (np.median(exterior) <= 2 and exterior_noise <= min(5, .5 * lip_texture)))
    return (smooth_exterior and np.quantile(lip,.25) >= 3.4
            and lip_texture >= max(6., .32*np.median(interior))
            and np.median(interior) >= 8.)


def visible_panel_edge(source, edge, turn, ppm, *, folded):
    """Find the printed panel separately from the exposed fold or cast shadow."""
    registered = aligned_edge(source, edge, turn, ppm)
    if registered is None:
        return None
    band, outside, _ = registered
    if folded:
        try:
            reference, points = fit_glass_card_edge(band, ppm)
        except ValueError:
            return None
        if len(points) < 10 or np.ptp(points[:, 0]) < .72*band.shape[1]:
            return None
    else:
        shadow = textured_shadow_boundary(band, ppm)
        if shadow is None:
            return None
        reference, _ = shadow

    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    texture = np.linalg.norm(np.diff(band.astype(np.float32), n=2, axis=1), axis=2) / 3**.5
    px = lambda mm: max(1, round(mm*ppm))
    width = band.shape[1]
    stations = np.arange(px(2.2), width-px(2.2), px(2.25))
    rows = np.arange(-px(.69), px(.23)+1) + outside
    local = np.full(len(stations), np.nan)

    def profile_at(profile, start, stop, direction=1):
        samples = rows[:,None] + direction*np.arange(px(start), px(stop)+1)
        return np.median(profile[samples], axis=1)

    for index, column in enumerate(stations):
        region = slice(column-px(.92), column+px(.92))
        colour = np.median(lab[:,region], axis=1)
        roughness = np.median(texture[:,region], axis=1)
        before = profile_at(colour, .07, .27, -1)
        after = profile_at(colour, .08, .29)
        remote = profile_at(colour, .94, 1.34, -1)
        contrast = np.linalg.norm(after-before, axis=1)
        gain = profile_at(roughness, .09, .31) - profile_at(roughness, .09, .31, -1)
        measured = np.polyval(reference, column)
        if folded:
            eligible = ((rows-outside >= -.43*ppm) & (rows-outside <= .12*ppm)
                        & (rows-measured >= .34*ppm) & (contrast >= 14)
                        & ((contrast >= 26) | (gain >= 3.5))
                        & (np.linalg.norm(before-remote, axis=1) >= 13))
        else:
            eligible = ((abs(rows-measured) <= .32*ppm) & (contrast >= 13)
                        & ((contrast >= 23) | (gain >= 2.6))
                        & (remote[:,0]-before[:,0] >= 16)
                        & ((after[:,0]-before[:,0] >= 7) | (gain >= 3.2)))
        if eligible.any():
            strength = contrast + np.minimum(gain, 20)*1.25
            local[index] = rows[np.argmax(np.where(eligible, strength, -1))] - outside
    valid = np.isfinite(local)
    if valid.sum() < 12:
        return None
    line = robust_line(stations[valid], local[valid], ppm)
    endpoints = np.polyval(line, [0, width-1])
    if endpoints.min() < -.41*ppm or endpoints.max() > .09*ppm:
        return None
    measured = np.polyval(line, stations)
    supported = abs(local-measured) <= .19*ppm
    if supported.mean() < .80 or min(part.mean() for part in np.array_split(supported, 8)) < .50:
        return None
    return stations, supported, measured


def confirmed_panel_section(panel, start, stop, ppm, width):
    """Require local measurements, with short low-contrast gaps bracketed on both sides."""
    if panel is None or stop <= start:
        return None
    stations, supported, offsets = panel
    on_section = (stations >= start) & (stations <= stop)
    if stop-start > 9*ppm and (not on_section.any() or supported[on_section].mean() < .65):
        return None
    measured = stations[supported]
    left = np.searchsorted(measured, start, side='right') - 1
    right = np.searchsorted(measured, stop)
    if left < 0 and start > 2.5*ppm:
        return None
    if right == len(measured) and stop < width-2.5*ppm:
        return None
    bounds = measured[max(left,0):right+1]
    if (len(bounds) < 2 or bounds[0]-start > 3*ppm or stop-bounds[-1] > 3*ppm
            or np.diff(bounds).max() > 9.5*ppm):
        return None
    used = supported & (stations >= bounds[0]) & (stations <= bounds[-1])
    return offsets[used]/ppm, float(supported[on_section].mean() if on_section.any() else 0.)


def confirmed_straight_sheet_section(source, edge, turn, ppm, start, stop):
    """Confirm a pale straight sheet edge while retaining any separate notch findings."""
    if stop-start < 20*ppm:
        return None
    face = measured_card_face(source, edge, turn, ppm)
    if face is None:
        return None
    line, stations, support = face
    relative = line - edge.depth
    if np.quantile(relative, .02) < -.47*ppm or np.quantile(relative, .98) > .07*ppm:
        return None
    between = (stations >= start) & (stations <= stop)
    if between.sum() < 8 or support[between].mean() < .83:
        return None
    return confirmed_panel_section((stations, support, relative[stations]),
                                   start, stop, ppm, len(relative))


def confirmed_card_shadow_section(source, edge, turn, ppm, start, stop):
    """Confirm a straight card edge through a measured scanner shadow."""
    from scan_card_shadow_edge import ink_at_cut, shadow_transition

    face = measured_card_face(source, edge, turn, ppm)
    if face is None:
        return None
    line, stations, support = face
    width = len(edge.depth)
    start = max(start, round(2.8*ppm))
    stop = min(stop, width-1-round(2.8*ppm))
    measured = stations[support & (stations >= start) & (stations <= stop)]
    if (stop-start < 20*ppm or len(measured) < 8 or measured[0]-start > 2.8*ppm
            or stop-measured[-1] > 2.8*ppm or np.diff(measured).max() > 5.5*ppm):
        return None
    columns = np.arange(width)
    body = (columns >= start) & (columns <= stop)
    relative = line-edge.depth
    # Allow the usual small inset. A strip of retained shadow or a visibly
    # deeper cut still needs review, even when the real paper edge is clear.
    if relative[body].min() < -.53*ppm or relative[body].max() > .17*ppm:
        return None
    aligned = aligned_edge(source, edge, turn, ppm, max_drift_mm=.68)
    if aligned is None:
        return None
    band, outside, cut = aligned
    depth = edge.depth-cut
    if np.max(abs(depth[body])) > .23*ppm or ink_at_cut(band, outside+depth, body, ppm):
        return None

    first = outside-round(1.86*ppm)
    shadow = shadow_transition(band[first:outside+round(1.18*ppm)], ppm)
    if shadow is None:
        return None
    shadow += first-outside-depth
    if (np.max(abs((shadow-relative)[body])) > .12*ppm
            or shadow[body].max() > .18*ppm):
        return None
    return shadow[body]/ppm, .90


def confirmed_card_face_section(source, edge, turn, ppm, start, stop):
    """Confirm a normal crop inset with a measured face and independent print texture."""
    from scan_card_print_recovery import transition_profiles
    from scan_card_shadow_edge import ink_at_cut

    face = measured_card_face(source, edge, turn, ppm)
    if face is None:
        return None
    line, samples, supported = face
    width = len(edge.depth)
    x = np.arange(width)
    body = (x >= max(start, round(2.8*ppm))) & (x <= min(stop, width-1-round(2.8*ppm)))
    measured = samples[supported & body[samples]]
    if (len(measured) < 12 or measured[0]-start > 5.2*ppm or stop-measured[-1] > 5.2*ppm
            or np.diff(measured).max() > 5.5*ppm):
        return None
    offset = line-edge.depth
    if offset[body].min() < -.55*ppm or offset[body].max() > .17*ppm:
        return None
    strip = aligned_edge(source, edge, turn, ppm, max_drift_mm=.68)
    if strip is None:
        return None
    band, outside, cut = strip
    if ink_at_cut(band, outside+edge.depth-cut, body, ppm):
        return None
    stations, depths, scores = transition_profiles(band, outside, ppm)
    same = abs((line-cut)[stations, None]-depths) <= .22*ppm
    print_support = (np.where(same, scores, 0).max(axis=1) >= 8)[body[stations]]
    if print_support.mean() >= .80 and min(s.mean() for s in np.array_split(print_support, 8)) >= .55:
        return offset[body]/ppm, float(print_support.mean())
    return None


def confirmed_local_shadow(source, edge, turn, ppm, start, stop):
    """Use a locally consistent print transition where adjacent artwork masks the shadow."""
    from scan_card_shadow_edge import ink_at_cut, shadow_transition

    width = len(edge.depth)
    if not 3*ppm <= stop-start <= 12*ppm or not 8*ppm < start < stop < width-8*ppm:
        return None
    aligned = aligned_edge(source, edge, turn, ppm, max_drift_mm=.68)
    if aligned is None:
        return None
    band, outside, cut = aligned
    depth = edge.depth-cut
    x = np.arange(width)
    flank = (x >= start-3*ppm) & (x <= stop+3*ppm)
    if np.max(abs(depth[flank])) > .13*ppm or ink_at_cut(band, outside+depth, flank, ppm):
        return None
    first = outside-round(1.86*ppm)
    end = outside+round(1.18*ppm)
    length = round(60*ppm)
    if width < length:
        return None
    # Fit the shadow with enough of the actual paper on both sides of the
    # report. Off-centre windows allow for dark artwork elsewhere on this side.
    for leading in (30, 18, 38):
        left = int(np.clip(round(start-leading*ppm), 0, width-length))
        right = left+length
        shadow = shadow_transition(band[first:end,left:right], ppm)
        if shadow is None:
            continue
        relative = shadow+first-outside-depth[left:right]
        measured = relative[flank[left:right]]
        if measured.min() >= -.41*ppm and measured.max() <= .12*ppm:
            return relative[start-left:stop-left+1]/ppm, .90
    return None


def confirmed_coloured_card_outline(source, edge, turn, ppm, start, stop, colour):
    """Confirm a light or layered paper rim by its physical outline and colour."""
    from scan_paper_face import loose_sheet_outline

    outline = loose_sheet_outline(source,edge,turn,ppm)
    if outline is None:
        return None
    columns, valid, depths = colour
    section = (columns>=start) & (columns<=stop)
    if section.sum() < 12:
        return None
    physical = outline-edge.depth-.10*ppm
    close = (valid & (abs(physical[columns]-depths)<=.24*ppm))[section]
    witnessed=columns[section][close]
    if (np.max(physical[start:stop+1]) > .08*ppm or np.min(physical[start:stop+1]) < -.43*ppm
            or close.mean()<.88 or min(part.mean() for part in np.array_split(close,16))<.55
            or len(witnessed)<12 or witnessed[0]-start>2.6*ppm or stop-witnessed[-1]>2.6*ppm
            or np.max(np.diff(witnessed))>6*ppm):
        return None
    return physical[start:stop+1]/ppm,float(close.mean())


def confirmed_fold_section(source, edge, turn, ppm, start, stop):
    """Confirm the printed panel in front of a separate, farther-out fold."""
    layer = visible_panel_edge(source,edge,turn,ppm,folded=True)
    if layer is not None:
        visible = confirmed_panel_section(layer,start,stop,ppm,len(edge.depth))
        if visible is not None:
            return visible
        x,support,depth = layer
        measured = x[support]
        # The end of an exposed fold can turn under a rounded corner.
        # Use the long measured section only when the cut agrees all
        # the way along its body and the short gap is at an endpoint.
        if (stop-start>=.9*len(edge.depth) and support.mean()>=.90
                and measured[0]-start<=5.4*ppm and stop-measured[-1]<=5.4*ppm
                and np.max(np.diff(measured))<=6*ppm
                and np.max(abs(depth[support]))<=.12*ppm):
            return depth[support]/ppm,float(support.mean())
    if not 2.5*ppm <= stop-start <= 11*ppm:
        return None
    from scan_card_print_recovery import transition_profiles
    from scan_paper_face import loose_sheet_outline

    strip = aligned_edge(source,edge,turn,ppm)
    outline = loose_sheet_outline(source,edge,turn,ppm)
    if strip is None or outline is None:
        return None
    band, outside, reference = strip
    x,depth,scores = transition_profiles(band,outside,ppm)
    at = (x>=start-2.6*ppm)&(x<=stop+2.6*ppm)
    if at.sum()<6:
        return None
    x,scores = x[at],scores[at]
    best = scores.argmax(axis=1)
    print_line = depth[best]
    fold_line = (outline-reference)[x]-.10*ppm
    supported = ((scores[np.arange(len(x)),best]>=16)&(abs(print_line)<=.19*ppm)
                 & (print_line-fold_line>=.30*ppm))
    if (supported.mean()<.85 or not supported[0] or not supported[-1]
            or np.ptp(print_line[supported])>.20*ppm):
        return None
    return print_line[supported]/ppm,float(supported.mean())


def confirm_side(image, edge, source, turn, ppm, sections, *, card=False, folded=False, sheet=False,
                 card_back=False):
    colour = colour_agreement(image,edge,source,turn,ppm)
    results = []
    shadow = None
    panel = None
    panel_checked = False
    pale_reading = None
    pale_checked = False
    cast = None
    cast_checked = False
    for issue in sections:
        a,b = issue['span_px']
        if issue.get('kind') == 'retained_backing':
            evidence = dict(basis='print raster at the cut',span_px=issue['span_px'],side=issue['side'])
            results.append(evidence if printed_at_cut(source,edge,turn,ppm,issue) else None)
            continue
        # The two sides of a paper cut meet in the corners. The primary audit
        # retains any separate report about a chamfer, corner or notch.
        start = max(a,round(2.2*ppm))
        stop = min(b,len(edge.depth)-round(2.2*ppm))
        # A continuous positive reading is required before replacing an
        # uncertain section. The two measurements may resolve different spans.
        for basis in ('colour and paper transition','print texture after scanner shadow'):
            if basis == 'colour and paper transition':
                x,supported,offset = colour
            else:
                if shadow is None:
                    shadow = shadow_agreement(source,edge,turn,ppm)
                x,supported,offset = shadow
            within=(x>=start)&(x<=stop)
            if distributed(x[within],supported[within],start,stop,ppm):
                values=offset[within&supported]/ppm
                results.append(dict(basis=basis,span_px=issue['span_px'],side=issue['side'],
                                    depth_mm=np.round(np.quantile(values,[.05,.95]),3).tolist(),
                                    coverage=round(float(supported[within].mean()),3)))
                break
        else:
            joined = None
            if 'kind' not in issue:
                shared = corroborated_shadow_sections(shadow,colour,start,stop,ppm)
                if shared is not None:
                    values,coverage,spans = shared
                    results.append(dict(basis='print texture corroborated by the paper colour',
                                        span_px=issue['span_px'],side=issue['side'],corroborated_spans_px=spans,
                                        depth_mm=np.round(np.quantile(values,[.05,.95]),3).tolist(),
                                        coverage=round(coverage,3)))
                    continue
                joined = joined_paper_face(source,edge,turn,ppm,start,stop)
                basis = 'paper transition between measured edges'
            elif issue['kind'] == 'missing_paper':
                joined = short_shadow_section(shadow,start,stop,ppm)
                basis = 'short paper section confirmed by print texture and both flanks'
                if joined is None and card_back and not folded:
                    joined = confirmed_short_shadow_raster(source,edge,turn,shadow,start,stop,ppm)
            if joined is None and card:
                if not panel_checked:
                    panel = visible_panel_edge(source, edge, turn, ppm, folded=folded)
                    panel_checked = True
                joined = confirmed_panel_section(panel, start, stop, ppm, len(edge.depth))
                basis = 'visible panel at the fold' if folded else 'printed face beyond scanner shadow'
            if joined is None and sheet and 'kind' not in issue:
                joined = confirmed_straight_sheet_section(source, edge, turn, ppm, start, stop)
                basis = 'straight sheet edge confirmed in the scan'
            if joined is None and card_back and not folded and turn in (1,3) and 'kind' not in issue:
                joined = confirmed_card_shadow_section(source, edge, turn, ppm, start, stop)
                basis = 'card edge confirmed beside scanner shadow'
            if joined is None and card_back and not folded and 'kind' not in issue and stop-start >= 35*ppm:
                joined = confirmed_card_face_section(source, edge, turn, ppm, start, stop)
                basis = 'card edge confirmed by the paper face'
            if joined is None and card_back and 'kind' not in issue and stop-start >= 35*ppm:
                joined = confirmed_coloured_card_outline(source,edge,turn,ppm,start,stop,colour)
                basis = 'card edge confirmed by the outline and paper colour'
            if joined is None and card and not folded and 'kind' not in issue:
                joined = confirmed_local_shadow(source, edge, turn, ppm, start, stop)
                basis = 'card edge confirmed beside scanner shadow'
            if joined is None and card_back and not folded and 'kind' not in issue:
                joined = confirmed_fold_section(source,edge,turn,ppm,start,stop)
                basis = 'printed panel in front of a measured fold'
            if joined is None and card and not folded and 'kind' not in issue and b-a <= 1.3*ppm:
                from scan_card_print_recovery import additional_printed_edge, pale_edge_ambiguity
                if not pale_checked:
                    pale_reading = additional_printed_edge(source,edge,turn,ppm)
                    pale_checked = True
                if pale_reading is not None and pale_edge_ambiguity(source,edge,turn,issue,pale_reading,ppm):
                    joined = (pale_reading.line[a:b+1]-edge.depth[a:b+1])/ppm, float(pale_reading.support.mean())
                    basis = 'pale paper confirmed inside the measured outline'
            if (joined is None and card and not card_back and not folded
                    and issue.get('kind') in (None,'missing_paper') and stop-start >= 10*ppm):
                from scan_card_print_recovery import shadow_bounded_outline
                from scan_paper_face import loose_sheet_outline
                if not cast_checked:
                    cast = shadow_bounded_outline(source,edge,turn,ppm,verify=True)
                    cast_checked = True
                if cast is not None:
                    boundary,coverage = cast
                    print_offset = (boundary-edge.depth)[start:stop+1]/ppm
                    confirms = print_offset.min() >= -.32 and print_offset.max() <= .12
                    if confirms and issue.get('kind')=='missing_paper':
                        physical = loose_sheet_outline(source,edge,turn,ppm)
                        outer_gap = (edge.depth-physical)[start:stop+1]/ppm
                        confirms = abs(np.median(outer_gap)-issue['depth_mm']) <= .19
                    if confirms:
                        joined = print_offset,coverage
                        basis = 'print edge confirmed inside the measured scanner shadow'
            if joined is not None:
                values, coverage = joined
                results.append(dict(basis=basis,span_px=issue['span_px'],
                                    side=issue['side'],depth_mm=np.round(np.quantile(values,[.05,.95]),3).tolist(),
                                    coverage=round(coverage,3)))
            else:
                results.append(None)
    return results


def confirm_reported_paper_edges(path, sources, dpi, audit, *, card=False, folded_edge=None, maxi=False,
                                 card_back=False):
    """Replace ambiguous findings with positive evidence from the original scan.

    Leave altered notch shapes and text margins to their own checks. This
    final confirmation does not alter the exported file.
    """
    from scan_paper_border_review import observations

    ppm = float(dpi or 0.)/25.4
    findings = audit.get('findings', ())
    unmeasured = audit.get('unmeasured', ())
    ambiguous = [item for item in findings if item['kind'] in ('missing_paper','retained_backing')] + list(unmeasured)
    if not ambiguous or len(sources)!=1 or not 5<=ppm<=78:
        return audit
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2] not in (3,4) or image.shape[0]*image.shape[1]>35_000_000:
        return audit
    if image.dtype == np.uint16:
        image = np.uint8(image >> 8)
    if image.shape[2] == 3:
        image = cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    cv.setRNGSeed(1)
    edges,source = observations(image,sources,ppm,revision=True)
    if source is None:
        return audit
    confirmed, evidence = set(), []
    for turn,side in enumerate(SIDES):
        sections = [item for item in ambiguous if item['side']==side]
        if not sections:
            continue
        folded = folded_edge == side
        straight_sheet = (card and not folded) or (maxi and turn in (1,3))
        checks = confirm_side(image, edges[turn], source, turn, ppm, sections,
                              card=card, folded=folded, sheet=straight_sheet, card_back=card_back)
        for issue, support in zip(sections, checks):
            if support:
                confirmed.add(id(issue))
                evidence.append(dict(support,original_finding=issue.get('kind','unmeasured')))
    if not evidence:
        return audit
    findings = [item for item in findings if id(item) not in confirmed]
    unmeasured = [item for item in unmeasured if id(item) not in confirmed]
    status = ('conflict' if any(not item.get('within_tolerance') for item in findings) else
              'unmeasured' if unmeasured else 'verified')
    return dict(audit, status=status, findings=findings, unmeasured=unmeasured,
                confirmed_sections=[*audit.get('confirmed_sections', ()), *evidence])
