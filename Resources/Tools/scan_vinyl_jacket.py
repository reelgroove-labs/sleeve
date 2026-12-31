#!/usr/bin/env python3
"""Cut a stitched vinyl jacket from four full-resolution OpenCV edge measurements."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


SIDES = ('top', 'right', 'bottom', 'left')


def unit(vector):
    return vector / np.linalg.norm(vector)


def points(matrix, coordinates):
    coordinates = np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)
    return cv.perspectiveTransform(coordinates[None], matrix)[0]


def scan_mapping(corners, shape):
    h, w = shape[:2]
    return cv.getPerspectiveTransform(np.float32(((0, 0), (w, 0), (w, h), (0, h))),
                                      np.float32(corners))


def diffuse_backing_edge(profile, outside, inside, peak, ppm):
    """Use the paper-side end of a broad transition from coloured backing."""
    shade = profile.mean(axis=1)
    out_light, in_light = outside.mean(), inside.mean()
    colour = (outside-out_light)-(inside-in_light)
    span = float(colour @ colour)
    if (span < 12**2 or np.ptp(outside) < 18 or np.ptp(inside) > 18
            or in_light < 192 or in_light-out_light < 20):
        return peak

    # Project out brightness before measuring how much backing hue remains.
    # A low-intensity shadow and a broad blend into the paper are different.
    chroma = profile-shade[:,None]-(inside-in_light)
    backing = chroma@colour/span
    reach = round(1.65*ppm)
    start, stop = max(0,peak-reach), min(len(shade),peak+reach+1)
    stable = max(3,round(.22*ppm))
    for end in range(peak+1,stop-stable+1):
        segment = slice(end,end+stable)
        if (np.max(backing[segment]) > .12
                or np.min(shade[segment]) < out_light+.88*(in_light-out_light)):
            continue
        coloured = np.flatnonzero(backing[start:end] >= .78)
        if not len(coloured):
            return peak
        begin = start+coloured[-1]
        width = end-begin
        if not (.48*ppm <= width <= 1.6*ppm and .15*ppm <= end-peak <= .95*ppm):
            return peak
        if np.min(shade[begin:end]) < out_light-10:
            return peak
        return end
    return peak


def sampler(image, anchor, normal, ppm, reach=2.8, width=3.0, use_backing=False):
    """Sample a strip on the native-pixel grid. Negative rows lie on the lid."""
    tangent = np.array([normal[1], -normal[0]])
    radius = round(reach * ppm)
    across = np.arange(-radius, radius+1)
    along = np.arange(-round(width*ppm/2), round(width*ppm/2)+1)
    xy = np.float32(anchor + across[:,None,None]*normal + along[None,:,None]*tangent)
    h, w = image.shape[:2]
    if np.any(xy < 3) or xy[:,:,0].max() > w-4 or xy[:,:,1].max() > h-4:
        return None
    strip = cv.remap(image, xy[:,:,0].copy(), xy[:,:,1].copy(), cv.INTER_LINEAR)
    if strip.shape[2] == 4 and np.percentile(strip[:,:,3], 8) < 250:
        return None
    profile = np.median(strip[:,:,:3], axis=1).astype(np.float32)
    smooth = cv.GaussianBlur(profile[:,None], (1,0), max(.8, .055*ppm))[:,0]
    outside = np.median(smooth[:max(3,round(.5*ppm))], axis=0)
    inside = np.median(smooth[-max(3,round(.5*ppm)):], axis=0)
    if np.linalg.norm(inside-outside) < 11:
        return None
    gradient = np.gradient(smooth, axis=0)
    strength = np.linalg.norm(gradient, axis=1)
    k = max(2, round(.10*ppm))
    peaks = cv.dilate(strength[:,None], np.ones((2*k+1, 1), np.uint8))[:,0]
    candidates = np.flatnonzero((strength == peaks) & (strength >= 3))
    candidates = candidates[(candidates > k) & (candidates < len(across)-k)]
    if not len(candidates):
        return None
    # Prefer the stable lid-to-card transition. A fall followed by an
    # equally sharp rise out of a shadow uses the inner transition.
    score = strength[candidates]*np.exp(-.4*(across[candidates]/ppm)**2)
    pos = candidates[np.argmax(score)]
    luma = gradient.mean(axis=1)
    if luma[pos] < -4:
        far = min(len(across)-k, pos+round(2.2*ppm))
        recovery = candidates[(candidates > pos) & (candidates < far) & (luma[candidates] > 3)]
        levels = smooth.mean(axis=1)
        if len(recovery):
            trough = pos + np.argmin(levels[pos:far])
            interior = min(outside.mean(), inside.mean())
            inside_peaks = recovery[(recovery >= trough) & (levels[trough] < interior-20)]
            if len(inside_peaks):
                pos = inside_peaks[np.argmax(luma[inside_peaks])]
    if use_backing:
        pos = diffuse_backing_edge(smooth,outside,inside,pos,ppm)
    return anchor + float(across[pos])*normal


def dark_paper_rim(image, anchor, normal, ppm):
    """Locate a sharp paper rim before a smooth shadow on a light backing."""
    tangent = np.array([normal[1], -normal[0]])
    across = np.arange(-round(3.2*ppm), round(2.4*ppm)+1)
    along = np.arange(-round(1.4*ppm), round(1.4*ppm)+1)
    xy = np.float32(anchor+across[:,None,None]*normal+along[None,:,None]*tangent)
    h, w = image.shape[:2]
    if np.min(xy) < 3 or xy[:,:,0].max() > w-4 or xy[:,:,1].max() > h-4:
        return None
    strip = cv.remap(image,xy[:,:,0].copy(),xy[:,:,1].copy(),cv.INTER_LINEAR)
    if strip.shape[2] == 4 and np.min(strip[:,:,3]) < 250:
        return None
    gray = cv.cvtColor(strip[:,:,:3],cv.COLOR_BGR2GRAY).astype(np.float32)
    light = np.median(gray,axis=1)
    level_width = round(.65*ppm)
    outside, inside = np.median(light[:level_width]), np.median(light[-level_width:])
    if outside < 162 or inside > 100 or outside-inside < 85:
        return None
    fine = np.median(np.abs(gray-cv.GaussianBlur(gray,(0,0),1.6*ppm/23.62)),axis=1)
    width = max(3,round(.23*ppm))
    plateau = float(np.median(fine[-level_width:]))
    peaks = np.flatnonzero((fine == cv.dilate(fine[:,None],np.ones((width,1),np.uint8))[:,0]) &
                           (fine >= max(6,1.30*plateau)))
    for i in peaks[::-1]:
        if not (-1.6*ppm <= across[i] <= 1.65*ppm) or i+width >= len(light):
            continue
        if np.median(light[i+2:i+width]) > inside+22:
            continue
        # A peak after the rim would have persistent paper texture on
        # both sides. A genuine rim borders the smooth shadow or backing.
        exterior = fine[max(0,i-2*width):i-2]
        if len(exterior) and np.median(exterior) < max(2.4,.74*plateau):
            return anchor+float(across[i])*normal
    # On a clean edge the abrupt light-to-dark step can dominate before
    # the paper texture rises. Require a bright plateau right at the step.
    levels = cv.GaussianBlur(light[:,None],(1,0), max(.8,.045*ppm))[:,0]
    steepness = -np.gradient(levels)
    i = int(np.argmax(steepness))
    if (width <= i < len(across)-width and abs(across[i]) <= 1.65*ppm and
            steepness[i] >= 15 and np.median(levels[i-width:i-2]) >= max(162,outside-25)):
        return anchor+float(across[i])*normal
    return None


def corroborated_dark_line(merged, scans, meta, anchors, normal, tangent, ppm, span):
    """Require the dark rim to repeat on the original tiles and across a side."""
    rims = [dark_paper_rim(merged, anchor, normal, ppm) for anchor in anchors]
    pending = [i for i, rim in enumerate(rims) if rim is not None]
    confirmed_indices = set()
    for item in meta['scans']:
        if not pending:
            break
        scan = cv.imread(str(scans[item['scan']]), cv.IMREAD_COLOR)
        if scan is None:
            raise ValueError(f'Unreadable scan: {item["scan"]}')
        transform = scan_mapping(item['corners'], scan.shape)
        inverse = np.linalg.inv(transform)
        for i in pending:
            anchor = anchors[i]
            a, b = points(inverse, [anchor, anchor + 100 * normal])
            source_rim = dark_paper_rim(scan, a, unit(b - a), ppm)
            if source_rim is not None and abs((points(transform, [source_rim])[0] - rims[i]) @ normal) <= .36 * ppm:
                confirmed_indices.add(i)
        pending = [i for i in pending if i not in confirmed_indices]
        del scan
    confirmed = [rims[i] for i in sorted(confirmed_indices)]
    if len(confirmed) < 14:
        return None
    x,y = np.asarray(confirmed)@tangent, np.asarray(confirmed)@normal
    keep = np.ones(len(x),dtype=bool)
    for _ in range(3):
        if keep.sum() < 12:
            return None
        slope,offset = np.polyfit(x[keep],y[keep],1)
        residual = y-(slope*x+offset)
        keep &= np.abs(residual) <= .27*ppm
    if keep.sum() < 12 or np.ptp(x[keep]) < .66*span or abs(slope) > .012:
        return None
    if len(set(np.minimum(5,((x[keep]-x.min())/(span/6)).astype(int)))) < 5:
        return None
    return slope,offset,residual,keep,len(confirmed)


def backing_on_cut(image, tangent, normal, along, slope, offset, ppm):
    """Check for continued backing hue on the proposed uncorrected cut."""
    at = along[:,None]*tangent+(slope*along+offset)[:,None]*normal
    offsets = np.array([-2.3,.50,2.2])*ppm
    across = np.arange(-8,9)*ppm/12
    xy = np.float32(at[:,None,None,:]+offsets[None,:,None,None]*normal+
                    across[None,None,:,None]*tangent)
    shape = xy.shape
    xy = xy.reshape(-1,shape[2],2)
    sampled = cv.remap(image,xy[:,:,0].copy(),xy[:,:,1].copy(),cv.INTER_LINEAR)
    sampled = sampled.reshape(*shape[:3],image.shape[2])
    profiles = np.median(sampled[:,:,:,:3],axis=2)
    light = profiles.mean(axis=2)
    chroma = profiles-light[:,:,None]
    direction = chroma[:,0]-chroma[:,2]
    strength = np.sum(direction**2,axis=1)
    fraction = np.sum((chroma[:,1]-chroma[:,2])*direction,axis=1)/np.maximum(strength,1)
    off_hue = np.linalg.norm(chroma[:,1]-chroma[:,2]-fraction[:,None]*direction,axis=1)
    marked = ((strength >= 12**2) & (fraction >= .32) & (off_hue <= 4) &
              (light[:,2]-light[:,1] >= 16) & (light[:,2] >= 192))
    if image.shape[2] == 4:
        marked &= np.min(sampled[:,:,:,3],axis=(1,2)) >= 250
    return along[:-1][marked[:-1]&marked[1:]]


def collect_sources(scans, meta, ppm, paper_edges):
    """Find edge seeds on previews and refine them on the original scans."""
    rows = []
    for item in meta['scans']:
        path = scans[item['scan']]
        image = cv.imread(str(path), cv.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unreadable scan: {path.name}')
        transform = scan_mapping(item['corners'], image.shape)
        scale = .25
        preview = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        for edge in paper_edges(preview, ppm*scale):
            step = 9*ppm
            half = edge['len']/(2*scale) - 6*ppm
            if half < step:
                continue
            anchor = edge['p']/scale
            normal = edge['n']
            scan_points = []
            for shift in np.arange(-half, half, step):
                point = sampler(image, anchor+shift*edge['d'], normal, ppm)
                if point is not None:
                    scan_points.append(point)
            if len(scan_points) < 5:
                continue
            p, q = points(transform, [anchor, anchor+100*normal])
            rows.append(dict(scan=path.name, transform=transform, source=np.array(scan_points),
                             mosaic=points(transform, scan_points), normal=unit(q-p),
                             source_normal=normal))
    return rows


def axes(edges):
    """Find the square axes without assuming scan orientation or a title."""
    normals = np.array([e['normal'] for e in edges])
    angles = np.arctan2(normals[:,1], normals[:,0])
    angle = np.angle(np.exp(4j*angles).mean())/4
    return np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])


def side_of(normal, basis):
    direction = basis @ normal
    if abs(direction[0]) > abs(direction[1]):
        return 3 if direction[0] > 0 else 1
    return 0 if direction[1] > 0 else 2


def recover_neutral_line(merged, anchors, normal, tangent, ppm, span):
    """Retry a neutral edge using wider profiles and a straight-line consensus."""
    points_ = [sampler(merged, point, normal, ppm, reach=5) for point in anchors]
    array = np.asarray([point for point in points_ if point is not None])
    if len(array) < 14:
        return None
    x, y = array@tangent, array@normal
    best = None
    for i, j in zip(*np.triu_indices(len(x),1)):
        if x[j]-x[i] < .45*span:
            continue
        slope = (y[j]-y[i])/(x[j]-x[i])
        if abs(slope) > .010:
            continue
        err = y-(slope*(x-x[i])+y[i])
        keep = np.abs(err) < .36*ppm
        if keep.sum() < 15 or np.ptp(x[keep]) < .66*span:
            continue
        if len(set(np.minimum(5,((x[keep]-x.min())/(span/6)).astype(int)))) < 5:
            continue
        score = (int(keep.sum()),-float(np.median(np.abs(err[keep]))))
        if best is None or score > best[0]:
            best = (score,keep)
    if best is None:
        return None
    keep = best[1]
    slope, offset=np.polyfit(x[keep],y[keep],1)
    return slope,offset,y-(slope*x+offset),keep,len(y)


def fit_jacket(merged, scans, meta, ppm, paper_edges):
    source_edges = collect_sources(scans, meta, ppm, paper_edges)
    if not source_edges:
        raise ValueError('No measurable paper edges on the partial scans')
    basis = axes(source_edges)
    normals = (basis[1], -basis[0], -basis[1], basis[0])
    grouped = [[] for _ in SIDES]
    for e in source_edges:
        side = side_of(e['normal'], basis)
        for point in e['mosaic']:
            found = sampler(merged, point, normals[side], ppm)
            if found is not None:
                grouped[side].append(found)
        e['side'] = SIDES[side]
    fitted = []
    for axis, side in enumerate(SIDES):
        if len(grouped[axis]) < 8:
            raise ValueError(f'Too few edge points on {side}')
        positions = np.asarray(grouped[axis]) @ normals[axis]
        median = np.median(positions)
        keep = np.abs(positions-median) <= .8*ppm
        along = np.asarray(grouped[axis])[keep] @ basis[axis%2]
        # This is only a seed. The full-resolution fit below still
        # requires the measured line to span most of the whole sleeve.
        if keep.sum() < 8 or keep.mean() < .60 or np.ptp(along) < 65*ppm:
            raise ValueError(f'No continuous straight jacket edge on {side}')
        fitted.append(float(np.median(positions[keep])))
    top, right, bottom, left = fitted
    edge_box = np.array([left, top, -right, -bottom])
    dimensions = (edge_box[2:]-edge_box[:2])/ppm
    if np.any((dimensions < 298) | (dimensions > 325)):
        raise ValueError('Measured outline does not fit a 12-inch jacket')

    # The source scans seed the outline. Now sample the entire merged
    # edge, including the halves between their best original landmarks.
    lines, stats, corrected_sides = [], [], set()
    dark_sides = set()
    for side, normal in enumerate(normals):
        axis = side % 2
        positions = np.arange(edge_box[axis]+8*ppm, edge_box[axis+2]-8*ppm, 7*ppm)
        tangent = basis[axis]
        anchors = positions[:,None]*tangent+fitted[side]*normal
        dense = [sampler(merged, point, normal, ppm) for point in anchors]
        checked = [(anchor, point) for anchor,point in zip(anchors,dense) if point is not None]
        candidates = [sampler(merged, anchor, normal, ppm, use_backing=True)
                      for anchor,_ in checked]
        shifts = [float((candidate-point)@normal) for candidate,(_,point) in zip(candidates,checked)
                  if candidate is not None and (candidate-point)@normal >= .14*ppm]
        broad = len(shifts)
        # Repeated changes on a whole side are evidence of a diffuse
        # backing transition. Isolated changes can be pale printed details.
        confirmed = np.asarray([point for _,point in checked])
        if len(confirmed) < 14:
            raise ValueError(f'Too few measurements along the full edge: {SIDES[side]}')
        x, y = confirmed@tangent, confirmed@normal
        keep = np.abs(y-fitted[side]) < .85*ppm
        for _ in range(3):
            if keep.sum() < 12:
                raise ValueError(f'No reliable line on {SIDES[side]}')
            slope, offset = np.polyfit(x[keep],y[keep],1)
            residual = y-(slope*x+offset)
            keep &= np.abs(residual) < max(.19*ppm, 3*np.median(np.abs(residual[keep])))
        recovered = False
        dark_refined = False
        if np.ptp(x[keep]) < .65*dimensions[axis]*ppm or abs(slope) > .012:
            neutral = recover_neutral_line(merged,anchors,normal,tangent,ppm,dimensions[axis]*ppm)
            if neutral is None:
                raise ValueError(f'No continuous paper edge on {SIDES[side]}')
            slope, offset, residual, keep, count = neutral
            recovered = True
            recovered_anchors = positions[:,None]*tangent+(slope*positions+offset)[:,None]*normal
            dark = corroborated_dark_line(merged,scans,meta,recovered_anchors,normal,tangent,ppm,dimensions[axis]*ppm)
            if dark is not None:
                new_slope,new_offset,_,_,_ = dark
                center = np.median(positions)
                if abs((new_slope-slope)*center+new_offset-offset) <= .80*ppm:
                    slope,offset,residual,keep,count = dark
                    dark_refined = True
                    dark_sides.add(SIDES[side])
        else:
            count = len(y)
        # A diffuse backing transition can change the measured edge
        # only when repeated evidence extends beyond isolated corner pixels.
        check = np.arange(edge_box[axis]+1.5*ppm,edge_box[axis+2]-1.5*ppm,1.25*ppm)
        hits = backing_on_cut(merged,tangent,normal,check,slope,offset,ppm) if broad > len(checked)/2 else []
        use_backing = len(hits) >= 4 and np.ptp(hits) >= 3.5*ppm
        if use_backing:
            corrected_sides.add(SIDES[side])
        backing_shift = float(np.percentile(shifts,75)) if use_backing else 0.
        first, last = edge_box[axis],edge_box[axis+2]
        span = last-first
        start_shift = end_shift = backing_shift
        if use_backing:
            # When backing is confirmed only at one end, retain the
            # measured line at the opposite end of the sleeve.
            if max(hits)-first < .10*span:
                end_shift = 0.
            elif last-min(hits) < .10*span:
                start_shift = 0.
        adjustment = (end_shift-start_shift)/span
        slope += adjustment
        offset += start_shift-first*adjustment
        inward = normal-slope*tangent
        lines.append((unit(inward),float(offset/np.linalg.norm(inward))))
        stats.append(dict(side=SIDES[side],samples=int(keep.sum()),all_samples=count,wide_profile_consensus=recovered,dark_rim_confirmed=dark_refined,
                          edge_offsets_mm=(np.percentile(residual[keep],[10,50,90])/ppm).tolist(),
                          broad_backing_samples=int(broad),used_backing_transition=bool(use_backing),
                          backing_shift_mm=backing_shift/ppm,backing_runs=len(hits),
                          backing_shift_ends_mm=[start_shift/ppm,end_shift/ppm]))
    for row in source_edges:
        side = row['side']
        if side not in corrected_sides and side not in dark_sides:
            continue
        source = cv.imread(str(scans[row['scan']]),cv.IMREAD_COLOR)
        normal = row['source_normal']
        row['original_source'] = row['source'].copy()
        if side in dark_sides:
            cut_normal, level = lines[SIDES.index(side)]
            mosaic = row['mosaic']
            anchors = mosaic+(level-mosaic@cut_normal)[:,None]*cut_normal
            anchors = points(np.linalg.inv(row['transform']),anchors)
            refined = [dark_paper_rim(source, point, normal, ppm) for point in anchors]
            row['source_method'] = ['card texture' if found is not None else 'original edge candidate'
                                    for found in refined]
        else:
            refined = [sampler(source, point, normal, ppm, use_backing=True) for point in row['source']]
            row['source_method'] = ['colour transition' if found is not None else 'original edge candidate'
                                    for found in refined]
        row['source'] = np.asarray([fallback if found is None else found
                                    for found,fallback in zip(refined,row['source'])])
        row['mosaic'] = points(row['transform'],row['source'])
    return lines, source_edges, stats


def inset_quad(lines, inset):
    corners=[]
    for i, (n, d) in enumerate(lines):
        prev, pos = lines[i-1]
        corners.append(np.linalg.solve(np.array([prev,n]), np.array([pos,d])+inset))
    return np.float32(corners)


def adjusted_quad(corners, lines, shifts):
    corrected = []
    for endpoints, (normal, _), (first, last) in zip(
            zip(corners, np.roll(corners, -1, axis=0)), lines, shifts):
        start = endpoints[0] + first * normal
        end = endpoints[1] + last * normal
        side = end - start
        inward = unit(np.array([-side[1], side[0]]))
        corrected.append((inward, float(start @ inward)))
    return inset_quad(corrected, 0.)


def warp_jacket(image, corners):
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    w, h = np.rint((sides[:2] + sides[2:]) / 2 + 1).astype(int)
    target = np.float32(((0, 0), (w-1, 0), (w-1, h-1), (0, h-1)))
    transform = cv.getPerspectiveTransform(corners, target)
    return cv.warpPerspective(image, transform, (int(w), int(h)), flags=cv.INTER_CUBIC)


def barcode_profile(gray):
    """Measure ink per row and how far its pattern departs from straight bars."""
    ink = gray < 100
    coverage = ink.mean(axis=1)
    variation = np.abs(ink-ink.mean(axis=0)).mean(axis=1)
    return np.column_stack((coverage,variation))


def barcode_margin(strip, edge, ppm, *, evidence=None):
    """Find a bar train and recover its clipped human-readable digits on white."""
    gray = cv.cvtColor(strip[:,:,:3],cv.COLOR_BGR2GRAY)
    y = edge + round(4*ppm)
    if y+round(2*ppm)>len(gray):
        return 0
    bars = gray[y:y+round(2*ppm)]
    ink = (bars < 100).mean(axis=0) > .85
    space = (bars > 175).mean(axis=0) > .85
    segs = np.flatnonzero(np.diff(np.r_[False,ink,False])).reshape(-1,2)
    segs = segs[(np.diff(segs,axis=1)[:,0] >= .09*ppm) & (np.diff(segs,axis=1)[:,0] <= 2*ppm)]
    if len(segs)<19:
        return 0
    for group in np.split(segs,np.where(segs[1:,0]-segs[:-1,1]>2.5*ppm)[0]+1):
        if len(group)<19:
            continue
        a,b = group[0,0],group[-1,1]
        if not 16*ppm < b-a < 65*ppm or np.mean(space[a:b]) < .24:
            continue
        field = gray[:y,a:b]
        dark = (field<100).mean(axis=1)
        white = (field>195).mean(axis=1)
        if min(dark[edge-1:edge+2])<.025 or min(white[edge-1:edge+2])<.32:
            continue
        run = max(3,round(.23*ppm))
        blank = (dark<.008)&(white>.93)
        quiet = np.flatnonzero(np.convolve(blank[:edge].astype(int),np.ones(run),mode='valid')==run)
        needed = int(edge-quiet[-1]-run) if len(quiet) else None
        # A failed recovery must not erase the observation of a cut through ink.
        if evidence is not None:
            evidence.update(span=[float(a/gray.shape[1]),float(b/gray.shape[1])],
                            ink_outside_px=needed,extension_px=0)
        if needed is None or not 0 < needed <= 1.25*ppm:
            if evidence is not None:
                evidence['unresolved'] = True
            return 0
        if evidence is not None:
            # Anchor both measurements to the first printed row, independent
            # of the amount of white paper actually retained at export.
            start = edge-needed
            start += int(np.flatnonzero((dark[start:]>=.025)&(white[start:]>=.32))[0])
            evidence['ink_profile'] = np.rint(255*barcode_profile(field[start:])).astype(int).tolist()
        return min(edge-2,needed+round(.50*ppm))
    return 0


def dark_margin(strip,edge,ppm):
    """Exclude a narrow coloured lip on a uniform dark edge. Protect printed details."""
    band = strip[edge:edge+round(1.6*ppm),:,:3].astype(np.float32)
    step = max(3,round(.24*ppm))
    n = band.shape[1]//step
    if n < 30:
        return 0
    levels = np.median(band[:,:step*n].reshape(len(band),n,step,3),axis=2)
    base = np.median(levels[-step*2:],axis=0)
    dark = (base.max(1)<58)&(np.ptp(base,axis=1)<17)
    if dark.mean()<.88 or np.mean(base.max(1)>130)>.005:
        return 0
    # Compare the outer fringe against the same columns farther in.
    # Require coloured backing outside, and reject isolated interior ink.
    exterior=strip[:round(.6*ppm),:,:3].astype(np.float32)
    if np.mean(np.ptp(exterior,axis=2)>12)<.25:
        return 0
    peak=np.percentile(levels.max(2),99,axis=1)
    chroma=np.percentile(np.ptp(levels,axis=2),99,axis=1)
    if max(chroma[:3])<12 or max(peak[:3])<55:
        return 0
    # Follow the exterior-connected fringe only. An isolated scuff farther
    # inside must neither cause a deeper trim nor hide the outer transition.
    depth=min(round(.85*ppm),len(peak)-step)
    if max(chroma[:3])>=20:
        for i in range(1,depth):
            if (max(chroma[i:i+step])<=max(.52*chroma[0],np.median(chroma[-step:])+6)
                    and peak[i]<.58*peak[0]):
                return i+1
    light=(peak>max(50,np.median(peak[-step:])+16)) | (chroma>max(13,np.median(chroma[-step:])+6))
    for i in range(1,depth):
        if not light[i:i+step].any():
            corners=np.maximum.reduce([np.percentile(band[:,cut].max(2),75,axis=1)
                                        for cut in (slice(0,round(3*ppm)),slice(-round(3*ppm),None))])
            if corners[0]>65 and np.min(corners[:depth])<.7*corners[0]:
                i=max(i,int(np.argmax(corners[:depth]<.7*corners[0])))
            for end in (band,band[:,::-1]):
                cast=np.median(np.ptp(end[:,:round(6*ppm)],axis=2),axis=1)
                if cast[0]>=9 and np.median(cast[depth:])<4:
                    clear=np.flatnonzero(cast[:depth]<4)
                    if len(clear)>=3:
                        i=max(i,int(clear[0])+1)
            return i+1
    return 0


def exposed_corner(extension, exterior, ppm):
    """Measure coloured backing exposed by extending a white paper fold."""
    tone=np.median(exterior[:,:round(2*ppm),:3].astype(float),axis=(0,1))
    hue=tone-tone.mean()
    if np.ptp(tone)<24:
        return 0
    limit=round(1.35*ppm)
    region=extension[:,:limit,:3].astype(float)
    if region.shape[1]<limit:
        return 0
    cast=(region-region.mean(2,keepdims=True))@hue/(hue@hue)
    connected=(cast>.19)&(region.max(2)>95)&(np.ptp(region,axis=2)>12)
    if connected[:,:2].mean()<.4:
        return 0
    clean=(~connected).all(0)
    width=max(3,round(.16*ppm))
    starts=np.flatnonzero(np.convolve(clean.astype(int),np.ones(width),mode='valid')==width)
    return int(starts[0])+2 if len(starts) else 0


def protect_print(image,corners,lines,shifts,ppm,*,barcodes=None):
    """Check all four sides in scan space before resampling the final rectangle."""
    from scan_vinyl_overlap import edge_mappings
    sides = np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)
    w,h = np.rint((sides[:2]+sides[2:])/2+1).astype(int)
    target=np.float32(((0,0),(w-1,0),(w-1,h-1),(0,h-1)))
    inv=cv.getPerspectiveTransform(target,adjusted_quad(corners,lines,shifts))
    out=shifts.copy()
    corner_limits=np.zeros(4)
    blank_side=np.zeros(4,dtype=bool)
    edge=round(2.5*ppm)
    for i,axis in enumerate(edge_mappings(h,w)):
        to_raw=inv@axis@np.array([[1.,0,0],[0,1,-edge],[0,0,1]])
        strip=cv.warpPerspective(image,to_raw,(int((w,h)[i%2]),edge+round(6.5*ppm)),
                                 flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP)
        evidence={}
        recover=barcode_margin(strip,edge,ppm,evidence=evidence)
        if evidence and barcodes is not None:
            barcodes[SIDES[i]]=evidence
        if recover:
            # Dark cover art may stop before the digits on a white fold.
            # Accept that fold only if the coloured backing stops outside
            # the recovered strip, across the full width of the jacket.
            outer=strip[:round(.35*ppm),:,:3].astype(np.float32)
            # If half a millimetre of padding would expose the scanner,
            # try only the blank run actually observed beyond the digits.
            minimum=evidence['ink_outside_px']+max(3,round(.23*ppm))
            for amount in ([recover,minimum] if minimum<recover else [recover]):
                g=strip[edge-amount:edge,:,:3]
                if strip.shape[2]==4 and np.any(strip[edge-amount:edge,:,3]<250):
                    continue
                white=(np.min(g,axis=2)>190)&(np.ptp(g,axis=2)<22)
                black=np.max(g,axis=2)<75
                if amount!=recover:
                    # The reduced padding may not expose coloured backing
                    # or force a second cut on an adjacent edge.
                    if np.any(np.ptp(g[0],axis=1)>=25):
                        continue
                if (np.median(np.ptp(outer,axis=2))>20 and
                        (np.ptp(g,axis=2)<25).mean()>.97 and white[0].mean()>.85 and
                        np.percentile(np.ptp(g[0],axis=1),99)<24):
                    for j,step in (((i-1)%4,1),((i+1)%4,-1)):
                        corner_limits[j]=max(corner_limits[j],exposed_corner(
                            g[:,::step],outer[:,::step],ppm))
                elif not (black.mean()>.70 and black[0].mean()>.70):
                    continue
                out[i]-=amount
                evidence['extension_px']=int(amount)
                break
        elif not evidence:
            out[i]+=dark_margin(strip,edge,ppm)
            # Never narrow a neighbouring edge carrying light print.
            face=strip[edge:edge+round(1.5*ppm),:,:3]
            blank_side[i]=np.percentile(face.max(2),99.8)<145
    for i in np.flatnonzero(blank_side & (corner_limits>0)):
        out[i]=np.maximum(out[i],shifts[i]+corner_limits[i])
    return out


def crop_jacket(raw, scans, pixels=None, measurements=None, *, barcodes=None):
    """Cut an already stitched and restored jacket in scan orientation."""
    from scan_edges import paper_edges
    from scan_vinyl_margin import source_margin_corrections

    inputs = {Path(path).name: Path(path) for path in scans}
    meta = json.loads(Path(str(raw) + '.scans.json').read_text())
    if len(inputs) != len(scans) or set(inputs) != {scan['scan'] for scan in meta['scans']}:
        raise ValueError('The stitch does not contain the same partial scans')
    dpi = float(meta['dpi'])
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError('The stitch has no valid resolution')
    ppm = dpi / 25.4
    image = cv.imread(str(raw), cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('Unreadable stitched scan')
    lines, _, _ = fit_jacket(image, inputs, meta, ppm, paper_edges)
    corners = inset_quad(lines, .5 * ppm)
    try:
        shifts = source_margin_corrections(corners, inputs, meta, ppm)
    except (MemoryError, cv.error):
        # The original measured rectangle is still usable if native
        # resampling cannot run. The exported edge receives its usual audit.
        shifts = np.zeros((4, 2))
    if pixels is not None:
        alternate = cv.imread(str(pixels), cv.IMREAD_UNCHANGED)
        if alternate is None or alternate.shape != image.shape:
            raise ValueError('The alternate stitch does not match the measured stitch')
        image = alternate
    shifts = protect_print(image, corners, lines, shifts, ppm, barcodes=barcodes)
    output = None
    if np.any(shifts):
        adjusted = warp_jacket(image, adjusted_quad(corners, lines, shifts))
        if adjusted.shape[2] == 3 or np.all(adjusted[:, :, 3] >= 250):
            output = adjusted
            if measurements is not None:
                measurements.update({side: np.round(ends / ppm, 3).tolist()
                                     for side, ends in zip(SIDES, shifts) if np.any(ends)})
    if output is None:
        if barcodes and np.any(shifts):
            for evidence in barcodes.values():
                evidence.update(extension_px=0, fallback=True)
        output = warp_jacket(image, corners)
    if output.ndim != 3 or output.shape[2] not in (3, 4):
        raise ValueError('The stitched jacket is not a colour image')
    if output.shape[2] == 4:
        if np.any(output[:, :, 3] < 250):
            raise ValueError('Missing scan pixels inside the measured jacket')
        output = output[:, :, :3]
    return output, dpi
