"""Measure the printed face beside a shadow or exposed fold in a registered scan."""

import cv2 as cv
import numpy as np

from kartonnen_single import textured_shadow_boundary
from scan_paper_border import SIDES


def aligned_edge(source, edge, turn, ppm, *, max_drift_mm=.45):
    """Sample both sides of a single straight candidate in source pixels."""
    raw, covered, pad = source
    positions = np.arange(len(edge.depth))
    center = (positions >= .07*len(positions)) & (positions < .93*len(positions))
    line = np.polyval(np.polyfit(positions[center], edge.depth[center], 1), positions)
    if np.quantile(abs(line[center]-edge.depth[center]), .98) > .10*ppm or np.ptp(line) > max_drift_mm*ppm:
        return None
    outside = round(2.4*ppm)
    y = (line+pad-outside)[None, :] + np.arange(round(5.1*ppm))[:, None]
    x = np.broadcast_to(positions+pad, y.shape)
    x, y = np.float32(x), np.float32(y)
    present = cv.remap(np.uint8(np.rot90(covered, turn)), x, y, cv.INTER_NEAREST)>0
    if not present[:, center].all():
        return None
    return cv.remap(np.rot90(raw, turn), x, y, cv.INTER_CUBIC), outside, line


def loose_sheet_outline(source, edge, turn, ppm):
    """Find a straight sheet edge supported by two fits of the raw scan."""
    from kartonnen_single import fit_glass_card_edge
    from scan_cd_sheet import quiet_paper_edge

    strip = aligned_edge(source, edge, turn, ppm)
    if strip is None:
        return None
    band, outside, cut = strip
    positions = np.arange(len(cut))
    try:
        quiet, quiet_points = quiet_paper_edge(band, ppm, try_normal=False)
        glass, glass_points = fit_glass_card_edge(band, ppm)
    except ValueError:
        return None
    for line, points, span in ((quiet, quiet_points, .48), (glass, glass_points, .76)):
        if (len(points) < 8 or np.ptp(points[:, 0]) < span * len(cut)
                or np.quantile(abs(points[:, 1] - np.polyval(line, points[:, 0])), .90) > .16 * ppm):
            return None
    a, b = np.polyval(quiet, positions), np.polyval(glass, positions)
    if np.quantile(abs(a - b), .95) > .24 * ppm:
        return None
    return cut + np.maximum(a, b) - outside + .10 * ppm


def measured_card_face(source, edge, turn, ppm):
    """Measure a straight paper face inside the adjacent scanner shadow."""
    from kartonnen_single import fit_glass_card_edge

    raw,covered,pad = source
    columns = np.arange(len(edge.depth))
    guard = round(2.8*ppm)
    if len(columns) < 70*ppm:
        return None
    middle = slice(guard,-guard)
    reference = np.polyval(np.polyfit(columns[middle],edge.depth[middle],1),columns)
    if np.quantile(abs(reference[middle]-edge.depth[middle]),.97) > .14*ppm:
        return None
    oriented, present = np.rot90(raw,turn),np.uint8(np.rot90(covered,turn))

    def read_strip(line, normal):
        y = np.float32(line[None,:]+pad+normal[:,None])
        x = np.float32(np.broadcast_to(columns[None,:]+pad,y.shape))
        return (cv.remap(oriented,x,y,cv.INTER_CUBIC),
                cv.remap(present,x,y,cv.INTER_NEAREST)>0)

    available = min(round(3.55*ppm), pad-2)
    if available < round(2.4*ppm):
        return None
    normal = np.arange(-available,round(2.4*ppm))
    band, visible = read_strip(reference,normal)
    if not visible[:,middle].all():
        return None
    try:
        fit, points = fit_glass_card_edge(band,ppm)
    except ValueError:
        return None
    if (len(points)<10 or np.ptp(points[:,0])<.74*len(columns)
            or np.quantile(abs(points[:,1]-np.polyval(fit,points[:,0])),.90)>.16*ppm):
        return None
    line = reference + np.polyval(fit,columns) + normal[0]
    normal = np.arange(-round(.74*ppm),round(.66*ppm)+1)
    band, visible = read_strip(line,normal)
    texture = np.linalg.norm(np.diff(band.astype(np.float32),n=2,axis=1),axis=2)/3**.5
    outside = (normal>=-.38*ppm)&(normal<=-.16*ppm)
    far = (normal>=-.72*ppm)&(normal<=-.50*ppm)
    inside = (normal>=.13*ppm)&(normal<=.43*ppm)
    smooth = (normal>=-.50*ppm)&(normal<=-.22*ppm)
    printed = (normal>=.11*ppm)&(normal<=.38*ppm)
    stations = np.arange(guard,len(columns)-guard,round(2.6*ppm))
    half = round(1.05*ppm)
    support = []
    for x in stations:
        sample = slice(x-half,x+half)
        patch = band[:,sample]
        a = np.median(patch[outside],axis=(0,1))
        b = np.median(patch[inside],axis=(0,1))
        remote = np.median(patch[far],axis=(0,1))
        difference = np.linalg.norm(b-a)
        light_paper = difference>=18 and difference>=.88*np.linalg.norm(remote-a) and np.mean(b-a)>=12
        outer_roughness = np.median(texture[smooth,sample])
        inner_roughness = np.median(texture[printed,sample])
        print_texture = inner_roughness>=3.3 and inner_roughness>=1.65*outer_roughness+.6
        support.append(visible[:,sample].all() and (light_paper or print_texture))
    support = np.asarray(support)
    if support.mean() < .83 or min(p.mean() for p in np.array_split(support,8)) < .60:
        return None
    return line, stations, support


def pale_card_face_outline(source, edge, turn, ppm):
    """Measure the pale face after a dark scanner shadow, along the whole side."""
    from scan_loose_maxi_geometry import robust_line

    strip = aligned_edge(source, edge, turn, ppm)
    if strip is None:
        return None
    band, outside, cut = strip
    grey = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    px = lambda mm: max(1, round(mm * ppm))
    block = px(2.2)
    columns = np.arange(2 * block, len(cut) - 2 * block, block)
    shadow_start = outside - px(1.65)
    points = []
    for column in columns:
        local = grey[:, column - block // 2:column + block // 2]
        profile = np.median(local, axis=1)
        paper = np.median(profile[outside + px(.7):outside + px(1.3)])
        trough = shadow_start + np.argmin(profile[shadow_start:outside + px(.15)])
        if paper < 205 or paper - profile[trough] < 44:
            continue
        reach = np.arange(trough + 1, outside + px(.45))
        sustained = (profile[reach[:, None] + np.arange(px(.18))] >= paper - 14).all(axis=1)
        if not sustained.any():
            continue
        face = reach[sustained.argmax()]
        rise = profile[face + px(.13)] - profile[face - px(.24)]
        if rise >= 11 and profile[face] - profile[trough] >= 43 and face - trough <= px(.85):
            points.append((column, face - outside))
    if len(points) < max(12, .72 * len(columns)):
        return None
    x, y = np.asarray(points).T
    line = robust_line(x, y, ppm)
    residual = abs(y - np.polyval(line, x))
    bands = np.histogram(x[residual < .20 * ppm], bins=np.linspace(0, len(cut), 9))[0]
    if np.min(bands) < 2 or np.quantile(residual, .9) > .14 * ppm:
        return None
    return cut + np.polyval(line, np.arange(len(cut))) + .12 * ppm


def pale_fold_line(source, edge, turn, ppm):
    """Trace the pale face of a folded panel independently of its outer layer."""
    from scan_loose_maxi_geometry import robust_line

    strip = aligned_edge(source, edge, turn, ppm)
    if strip is None:
        return None
    band, outside, cut = strip
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
    px = lambda mm: max(1, round(mm*ppm))
    stations = np.arange(px(2.5),len(cut)-px(2.5),px(1.4))
    rows = outside+np.arange(-px(1.08),px(.47))
    readings = []
    for column in stations:
        profile = np.median(gray[:,column-px(.72):column+px(.72)],axis=1)
        inside = np.median(profile[outside+px(.41):outside+px(.80)])
        before = profile[rows[:,None]-np.arange(px(.10),px(.25)+1)].mean(axis=1)
        after = profile[rows[:,None]+np.arange(px(.12),px(.27)+1)].min(axis=1)
        fit = (inside>=213) & (after >= inside-17) & (after-before>=19)
        readings.append(rows[fit.argmax()]-outside if fit.any() else np.nan)
    values = np.asarray(readings)
    supported = np.isfinite(values)
    if supported.sum()<24 or supported.mean()<.86 or min(v.mean() for v in np.array_split(supported,8))<.70:
        return None
    fitted = robust_line(stations[supported],values[supported],ppm)
    if np.quantile(abs(values[supported]-np.polyval(fitted,stations[supported])),.90)>.14*ppm:
        return None
    return cut+np.polyval(fitted,np.arange(len(cut)))


def pale_face_in_shadow(band, zero, ppm):
    """Require a connected shadow trough leading into broadly pale paper."""
    light = cv.cvtColor(band, cv.COLOR_BGR2GRAY).astype(np.float32)
    zones = np.array_split(light, 28, axis=1)
    profile = np.stack([np.median(zone, axis=1) for zone in zones], axis=1)
    width = light.shape[1]
    x = (np.arange(len(zones))+.5)*width/len(zones)
    px = lambda mm: max(1, round(mm*ppm))
    paper = np.median(profile[zero+px(.90):zero+px(1.70)], axis=0)
    far = np.median(profile[zero-px(1.8):zero-px(1.1)], axis=0)
    trough = np.min(profile[zero-px(.45):zero+px(.16)], axis=0)
    reaches = np.arange(zero+px(.065),zero+px(.72)+1)
    crossing = profile[reaches[:, None]+np.arange(px(.24)), :]
    recovered = (crossing >= (paper-17)[None, None, :]).all(axis=1)
    face = reaches[recovered.argmax(axis=0)]
    rises = profile[face+px(.10),np.arange(len(x))]-profile[face-px(.14),np.arange(len(x))]
    # Printed rules and already-clean pale margins don't have the graded
    # outside descent of a scanner shadow.
    darkening = profile[zero-px(.50)]-profile[zero-px(1.02)]
    valid = (recovered.any(axis=0) & (paper>=205) & (paper-profile[zero]>=25)
             & (far-trough>=32) & (darkening<=-14) & (rises>=16))
    if valid.sum()<11 or np.ptp(x[valid])<.39*width:
        return None
    line = np.polyfit(x[valid],face[valid]-zero,1)
    best = valid & (abs((face-zero)-np.polyval(line,x))<.16*ppm)
    if best.sum()<11 or np.ptp(x[best])<.39*width:
        return None
    line = np.polyfit(x[best],face[best]-zero,1)
    transition = np.polyval(line,np.arange(width))
    if np.ptp(transition)>.30*ppm or np.quantile(transition,.10)<.07*ppm:
        return None
    return transition


def face_trim(source, edge, turn, ppm):
    """Accept a trim only when the retained strip ends at a measured face."""
    strip = aligned_edge(source,edge,turn,ppm)
    if strip is None:
        return None
    band, outside, _ = strip
    columns = np.arange(band.shape[1])
    measured = textured_shadow_boundary(band,ppm)
    if measured is not None:
        boundary = np.polyval(measured[0],columns)-outside
        mid = np.quantile(boundary,[.07,.5,.93])/ppm
        if .09<=mid[1]<=.46 and mid[0]>=-.035 and mid[2]<=.43 and mid[2]-mid[0]<=.38:
            return int(np.ceil(np.quantile(boundary,.94)+.035*ppm)), 'texture'
    pale = pale_face_in_shadow(band,outside,ppm)
    if pale is not None and np.max(pale) <= .75*ppm:
        return int(np.ceil(np.max(pale)+.02*ppm)), 'pale face'
    return None


def extends_printed_design(band, zero, extension, ppm):
    """Look for separated dark print strokes on a pale face across the cut."""
    light = cv.cvtColor(band,cv.COLOR_BGR2GRAY)
    width = light.shape[1]
    x = np.arange(width)
    outside = np.rint(zero-extension*.68).astype(int)
    inside = zero+max(2,round(.20*ppm))
    offsets = np.arange(-1,2)
    a = np.median(light[outside[None,:]+offsets[:,None],x],axis=0).astype(np.float32)
    b = np.median(light[inside+offsets],axis=0).astype(np.float32)
    a = cv.GaussianBlur(a[None,:],(0,0),1.2).ravel()
    b = cv.GaussianBlur(b[None,:],(0,0),1.2).ravel()
    core = (x>=.045*width)&(x<=.955*width)&(extension>=.14*ppm)
    dark = (a<=65)&(b<=65)
    pale = (a>=153)&(b>=153)
    if np.mean(dark&core)<.10 or np.mean(pale&core)<.16:
        return False
    step = max(3,round(.21*ppm))
    da, db = a[2*step:]-a[:-2*step], b[2*step:]-b[:-2*step]
    consecutive = (abs(da)>=65)&(abs(db)>=65)&(da*db>0)&core[step:-step]
    starts = np.flatnonzero(consecutive&~np.r_[False,consecutive[:-1]])
    sites = []
    for i in starts:
        if not sites or i-sites[-1] >= 1.4*ppm:
            sites.append(i)
    return len(sites)>=2


def clipped_face_extension(source, edge, turn, room, ppm):
    """Keep contiguous printed strokes where two source measurements agree."""
    strip = aligned_edge(source,edge,turn,ppm)
    if strip is None:
        return None
    band, outside, line = strip
    measured = textured_shadow_boundary(band,ppm)
    if measured is None:
        return None
    distance = outside-np.polyval(measured[0],np.arange(len(line)))
    if np.quantile(abs(distance-room),.92)>.30*ppm:
        return None
    extension = np.minimum(room-.15*ppm,distance-.075*ppm)
    if np.min(extension)<.045*ppm or np.median(extension)<.15*ppm or np.max(extension)>.52*ppm:
        return None
    if not extends_printed_design(band,outside,extension,ppm):
        return None
    return line-extension


def bevel_backing_cut(image, edges, source, finding, ppm):
    """Follow a measured straight bevel when the short side flags the same corner."""
    from scan_loose_maxi_geometry import fit_edge, measure_edge

    turn = finding['turn']
    if turn not in (1,3):
        return None
    a,b = finding['span_px']
    at_start = b<=4.2*ppm
    if not at_start and len(edges[turn].depth)-1-a>4.2*ppm:
        return None
    adjacent = 0 if (turn==1)==at_start else 2
    end = 'end' if at_start else 'start'
    raw,covered,pad = source
    options = dict(source_coverage=covered)
    try:
        seen,observed,length = measure_edge(raw,image[:,:,3],adjacent,pad,ppm,chromatic=True,**options)
        fitted,details = fit_edge(seen,observed,length,ppm,allow_notches=True,near_corner=True)
        tip = details['ends'].get(end,{}).get('tip')
        if tip is None:
            return None
        seen,observed,_ = measure_edge(raw,image[:,:,3],adjacent,pad,ppm,**options)
    except (ValueError,cv.error):
        return None
    height,width = tip
    if not (1.7*ppm<=width<=6.5*ppm and .11<=height/width<=.55):
        return None
    measured = seen if end=='start' else length-1-seen
    diagonal = (measured>=.55*ppm)&(measured<=.86*width)
    flat = (measured>=width+.35*ppm)&(measured<=width+2.1*ppm)
    for support in (diagonal,flat):
        if support.sum()<7 or np.quantile(abs(fitted[seen[support]]-observed[support]),.85)>.14*ppm:
            return None
    extent = np.arange(length) if end=='start' else np.arange(length)[::-1]
    depth = edges[adjacent].depth
    flank = (extent>=width+.35*ppm)&(extent<=width+2.1*ppm)
    clearance = np.median((depth-fitted)[flank])
    if not .07*ppm<=clearance<=.28*ppm:
        return None
    positions = np.flatnonzero(extent<=width)
    limit = fitted[positions]+clearance
    change = limit-depth[positions]
    present = depth[positions]<np.rot90(image,adjacent).shape[0]-1
    useful = (extent[positions]>=.5*ppm)&(extent[positions]<=.90*width)&present
    if not useful.any() or not .07*ppm<=np.median(change[useful])<=.25*ppm:
        return None
    if np.max(change[present])>.35*ppm:
        return None
    fixed = image.copy()
    alpha = np.rot90(fixed[:,:,3],adjacent)
    rows = np.arange(alpha.shape[0])[:,None]
    reduced = np.uint8(np.rint(255*np.clip(rows-limit+.5,0,1)))
    alpha[:,positions] = np.minimum(alpha[:,positions],reduced)
    return fixed,SIDES[adjacent]


def printed_rule_outline(image, source, edge, turn, ppm):
    """Recover a printed rule where independent readings agree on the outer paper line."""
    from scan_loose_maxi_geometry import measure_edge, robust_line
    from scan_paper_border_review import joined_runs

    raw,covered,pad = source
    x = np.arange(len(edge.depth))
    core = (x>=.05*len(x))&(x<=.95*len(x))
    lines = []
    for chromatic in (False,True):
        try:
            seen,depth,_=measure_edge(raw,image[:,:,3],turn,pad,ppm,chromatic=chromatic,
                                      source_coverage=covered,first_contact=True)
        except ValueError:
            return None
        keep = core[seen]
        if keep.sum()<60 or np.ptp(seen[keep])<.77*len(x):
            return None
        fit = np.polyval(robust_line(seen[keep],depth[keep],ppm),x)
        if np.quantile(abs(fit[seen[keep]]-depth[keep]),.90)>.10*ppm:
            return None
        lines.append(fit)
    if np.quantile(abs(lines[0]-lines[1]),.95)>.15*ppm:
        return None
    centre_line = (lines[0]+lines[1])*.5
    outside = centre_line+np.max((np.maximum(*lines)-centre_line)[core])
    previous = np.polyval(robust_line(x[core],edge.depth[core],ppm),x)
    if np.quantile(abs(previous[core]-edge.depth[core]),.98)>.12*ppm:
        return None
    # Use one straight line through the measured side. Keep the existing
    # corner shape at each end, beyond the range with reliable samples.
    straight_weight = np.clip(np.minimum(x,len(x)-1-x)/(.05*len(x)),0.,1.)
    residual = edge.depth-previous
    straight_weight *= np.clip((.22*ppm-np.abs(residual))/(.07*ppm),0.,1.)
    outline = outside+.18*ppm+residual*(1.-straight_weight)
    gain = edge.depth-outline
    if np.quantile(gain[core],.05)<.09*ppm or np.max(gain[core])>.65*ppm:
        return None
    inset = round(.30*ppm)
    rows = (outside+pad-inset)[None,:]+np.arange(round(1.7*ppm))[:,None]
    columns = np.broadcast_to(x+pad,rows.shape)
    columns,rows = np.float32(columns),np.float32(rows)
    patch = cv.remap(np.rot90(raw,turn),columns,rows,cv.INTER_CUBIC)
    available = cv.remap(np.uint8(np.rot90(covered,turn)),columns,rows,cv.INTER_NEAREST)>0
    shade = cv.cvtColor(patch,cv.COLOR_BGR2GRAY).astype(np.float32)
    distance = max(2,round(.13*ppm))
    for depth in range(round(.19*ppm),round(.70*ppm)+1):
        y = inset+depth
        ink = (core & available[y-distance:y+distance+1].all(axis=0)
               & (shade[y]<120) & (shade[y-distance]-shade[y]>=54) & (shade[y+distance]-shade[y]>=54)
               & (depth+.055*ppm<edge.depth-outside))
        for a,b in joined_runs(ink,3):
            if b-a>=1.55*ppm and ink[a:b].mean()>.70:
                return outline
    return None
