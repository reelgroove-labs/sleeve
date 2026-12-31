"""Verify and, where the source supports it, repair an exported paper outline."""
from pathlib import Path
import os
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image, PngImagePlugin

from scan_paper_border import SIDES, backing_palette, measure_side
from scan_paper_registration import register_paper


MISSING_PAPER_MM = .82


def runs(mask):
    indices = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(indices[::2], indices[1::2])


def joined_runs(selection, gap):
    merged = []
    for start, end in runs(selection):
        if merged and start-merged[-1][1] <= gap:
            merged[-1] = merged[-1][0], end
        else:
            merged.append((start, end))
    return merged


def notch_measurements(edge, ppm):
    """Compare a shoulder in the PNG with its independently measured shape."""
    seen=edge.columns[edge.valid]
    if len(seen)<70:
        return []
    depth=edge.depth[seen]
    absolute=depth+edge.offsets[edge.valid]
    q05,q95=np.quantile(depth,[.05,.95])
    if q95-q05<.8*ppm:
        return []
    try:
        from scan_loose_maxi_geometry import fit_edge, fit_rounded_end, oriented_observations
        length=len(edge.depth)
        _,source=fit_edge(seen,absolute,length,ppm,allow_notches=True,near_corner=True)
        _,export=fit_edge(seen,depth,length,ppm,allow_notches=True,near_corner=True)
        if source['ends'].keys()!=export['ends'].keys():
            return []
        mismatches=[]
        for side,shape in source['ends'].items():
            src_u,src_y=oriented_observations(side,(seen,absolute),length,source['line'])
            out_u,out_y=oriented_observations(side,(seen,depth),length,export['line'])
            a=fit_rounded_end(src_u,src_y,shape['shoulder'],ppm)
            b=fit_rounded_end(out_u,out_y,export['ends'][side]['shoulder'],ppm)
            if a is None or b is None:
                continue
            width_a=a[2]*a[3:5]
            width_b=b[2]*b[3:5]
            corner=np.argmax(width_b-width_a)
            difference=width_b[corner]-width_a[corner]
            # A broad round join has a less precisely located endpoint
            # than a crisp die cut. Require a larger excess there.
            threshold=(.28 if width_a[corner]>=.38*ppm else .14)*ppm
            if difference<threshold or width_b[corner]<1.35*width_a[corner]:
                continue
            bounds=np.asarray([a[1]-width_a[0],a[1]+a[2]+width_a[1]])
            if side=='end':bounds=length-1-bounds[::-1]
            mismatches.append((side,a,source['line'],bounds,difference))
        return mismatches
    except (ImportError,ValueError):
        return []


def assessment(edges, ppm, excluded=()):
    findings, open_sections, samples = [], [], {}
    for turn, (side, edge) in enumerate(zip(SIDES,edges)):
        if side in excluded:
            continue
        x, observed = edge.columns, edge.valid
        samples[side] = int(observed.sum())
        # A tiny isolated signal can be the AA fringe or a paper fibre.
        # A continuous strip or a group of distinct points needs attention.
        for kind, selection, minimum in (
            ('retained_backing',observed & edge.backing & (edge.offsets > .115*ppm),.24),
            ('missing_paper',observed & edge.paper & (edge.offsets < -MISSING_PAPER_MM*ppm),1.25),
        ):
            step = max(1,int(np.median(np.diff(x))))
            gap = round((2.0 if kind == 'missing_paper' else .22)*ppm/step)
            for start, end in joined_runs(selection, gap):
                length = (x[end-1]-x[start])/ppm
                if length < minimum or selection[start:end].mean() < .61:
                    continue
                # The two normals meet at chamfers and corners. A short gap
                # at such a junction does not prove that either side lost print.
                near_corner=min(x[start],len(edge.depth)-1-x[end-1]) < 5.*ppm
                if kind=='missing_paper' and near_corner and length<3.0:
                    continue
                strong = edge.offsets[start:end][selection[start:end]]
                findings.append(dict(side=side,turn=turn,kind=kind,
                                     span_px=[int(x[start]),int(x[end-1])],
                                     depth_mm=round(float(np.median(abs(strong))/ppm),3)))
        if turn in (0,2):
            for name,_,_,bounds,difference in notch_measurements(edge,ppm):
                findings.append(dict(side=side,turn=turn,kind='rounded_notch',end=name,
                                     span_px=list(map(int,bounds)),depth_mm=round(float(difference)/ppm,3),
                                     within_tolerance=bool(difference<.22*ppm)))
        # Report gaps between supported zones separately. A gap at a narrow
        # notch or at an uncertain fold is worth seeing even on a sound sheet.
        if observed.mean() < .67:
            open_sections.append(dict(side=side,span_px=[int(x[0]),int(x[-1])],
                                      coverage=round(float(observed.mean()),3)))
        else:
            for a,b in runs(~observed):
                if x[b-1]-x[a] > max(2.4*ppm,.055*len(edge.depth)):
                    open_sections.append(dict(side=side,span_px=[int(x[a]),int(x[b-1])],
                                              coverage=0.))
    state = 'conflict' if any(not f.get('within_tolerance') for f in findings) else (
        'unmeasured' if open_sections else 'verified')
    return dict(status=state,source_samples=samples,findings=findings,unmeasured=open_sections,
                side_lengths={side:len(edge.depth) for side,edge in zip(SIDES,edges)})


def repaired_depth(edge, findings, ppm):
    length = len(edge.depth)
    original = edge.depth.astype('float32')
    adjusted = original.copy()
    x = edge.columns
    for problem in findings:
        start, stop = problem['span_px']
        backing = problem['kind'] == 'retained_backing'
        margin = .62*ppm if backing else 1.1*ppm
        left, right = max(0,start-round(margin)), min(length-1,stop+round(margin))
        use = edge.valid & (x >= left-.14*ppm) & (x <= right+.14*ppm)
        measured_x = x[use]
        if len(measured_x) < 6:
            continue
        # When recovering paper, demand registered detail along the whole
        # change. Do not extrapolate past an unseen fold.
        if not backing and (measured_x[0]-left > .32*ppm or right-measured_x[-1] > .32*ppm):
            continue
        line = (original[measured_x]+edge.offsets[use]).astype('float32')
        stations = np.arange(left,right+1)
        plotted = np.column_stack((measured_x,line)).astype('float32')
        vx,vy,x0,y0 = cv.fitLine(plotted,cv.DIST_HUBER,0,.01,.01).ravel()
        slope = vy/vx if abs(vx)>1e-5 else np.inf
        straight = np.isfinite(slope) and np.quantile(abs(line-(y0+slope*(measured_x-x0))),.90)<.14*ppm
        gap = np.max(np.diff(measured_x),initial=0)
        if straight and gap <= 2.0*ppm:
            proposed = y0+slope*(stations-x0)
        elif gap <= .48*ppm:
            support = cv.medianBlur(line[None],3)
            support = cv.GaussianBlur(support,(5,1),.86,borderType=cv.BORDER_REPLICATE)[0]
            proposed = np.interp(stations,measured_x,support)
        else:
            continue
        proposed += (.068 if backing else .41)*ppm
        change = proposed-original[stations]
        if backing:
            change = np.clip(change,0,.62*ppm)
        else:
            change = np.clip(change,-1.48*ppm,0)
        weight = np.ones(len(stations))
        if left:
            weight = np.minimum(weight,(stations-left)/max(1,start-left))
        if right < length-1:
            weight = np.minimum(weight,(right-stations)/max(1,right-stop))
        change *= weight**2*(3.-2.*weight)
        updated = original[stations]+change
        adjusted[stations] = (np.maximum if backing else np.minimum)(adjusted[stations],updated)
    return adjusted


def refined_notches(edge, ppm, *, use_normal_offset=False):
    """Follow the raw notch while retaining the clearance on each straight flank."""
    from scan_loose_maxi_geometry import rounded_shoulder

    original = edge.depth.astype('float32')
    revised = original.copy()
    pixels = np.arange(len(original))
    x = edge.columns[edge.valid]
    for side, params, line, bounds, _ in notch_measurements(edge, ppm):
        u = pixels if side == 'start' else len(original)-1-pixels
        height, _, _, _, _, lower = params
        shoulder = rounded_shoulder(u,params)
        shape = np.polyval(line,pixels)+shoulder
        minimum, maximum = bounds
        before = (x > minimum-2.6*ppm) & (x < minimum-.45*ppm)
        after = (x > maximum+.45*ppm) & (x < maximum+2.6*ppm)
        if min(before.sum(),after.sum()) < 9:
            continue
        if use_normal_offset:
            # Try a uniform clearance on a second pass only when both
            # straight flanks support it in the direct scan measurements.
            measured = -edge.offsets[edge.valid]
            left, right = (np.median(measured[flank]) for flank in (before,after))
            if min(left,right) < .13*ppm or max(left,right) > .68*ppm:
                continue
            if abs(left-right) > .14*ppm:
                continue
            inset = np.median(measured[before|after])
            slope = np.gradient(shape)
            norm = np.hypot(1.,slope)
            shifted_x = pixels-inset*slope/norm
            if np.any(np.diff(shifted_x) <= 0):
                continue
            outline = np.interp(pixels,shifted_x,shape+inset/norm)
            blend, reach = 1.1, 1.5
        else:
            # Preserve the measured start and finish of the slope. A normal
            # offset moves those points sideways and bends a short paper join.
            clearance = original[x]-shape[x]
            left, right = (float(np.median(clearance[flank])) for flank in (before,after))
            if min(left,right) < .13*ppm or max(left,right) > .68*ppm:
                continue
            ledge = np.clip((shoulder-lower)/(height-lower),0,1)
            near, far = (left,right) if side == 'start' else (right,left)
            outline = shape+far+(near-far)*ledge
            blend, reach = 2.3, 1.4
        weight = np.clip(np.minimum(pixels-minimum,maximum-pixels)/(blend*ppm)+reach,0,1)
        change = (outline-original)*weight**2*(3.-2.*weight)
        if np.max(abs(change)) <= .44*ppm:
            revised += change
    return revised


def measured_outline(raw, covered, mask, edge, turn, findings, pad, ppm, *, use_normal_offset=False):
    """Use one continuous source fit on a straight side or a die-cut flap."""
    original=edge.depth.astype('float32')
    if not findings:
        return original
    x=edge.columns[edge.valid]
    absolute=original[x]+edge.offsets[edge.valid]
    if turn in (1,3):
        if edge.valid.mean()<.77:
            return original
        points=np.column_stack((x,absolute)).astype('float32')
        vx,vy,x0,y0=cv.fitLine(points,cv.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<1e-5:
            return original
        fitted=y0+(vy/vx)*(np.arange(len(original))-x0)
        if np.quantile(abs(fitted[x]-absolute),.90)>.14*ppm:
            return original
        line=fitted+.19*ppm
        if np.quantile(abs(line[x]-original[x]),.95)>.42*ppm:
            return original
        return line
    if any(f['kind']=='rounded_notch' for f in findings):
        return refined_notches(edge,ppm,use_normal_offset=use_normal_offset)
    # A recovery that touches a folded transition must recover the entire
    # measured line. Patching just one confirmed stretch would add a step.
    spread=np.quantile(absolute,.94)-np.quantile(absolute,.06) if len(x)>10 else 0.
    if spread<.75*ppm:
        return repaired_depth(edge,findings,ppm)
    try:
        from scan_loose_maxi_geometry import fit_edge, inset_profile, measure_edge, rounded_cut
        samples=[]
        models=[]
        for chromatic in (False,True):
            positions,depth,length=measure_edge(raw,mask,turn,pad,ppm,chromatic=chromatic,source_coverage=covered)
            fitted,info=fit_edge(positions,depth,length,ppm,allow_notches=True,near_corner=True)
            samples.append((positions,depth))
            models.append((fitted,info))
    except (ImportError,ValueError,cv.error):
        return original
    (first,a),(second,b)=models
    if (set(a['ends'])!=set(b['ends']) or np.quantile(abs(first-second),.97)>.20*ppm
            or min(a['samples'],b['samples'])<.68*length/max(1,round(.16*ppm))):
        return original
    inset_mm=.29
    fitted=inset_profile(length,b,inset_mm*ppm,pad=pad)
    fitted=rounded_cut(fitted,length,b,samples[0],ppm,pad,samples[1],inset_mm=inset_mm)
    line=fitted[pad:-pad]
    if np.quantile(abs(line[x]-original[x]),.95)>1.65*ppm:
        return original
    return line


def isolated_card_extension(edge, findings, ppm):
    """Keep a straight card edge when only a short outward repair is supported."""
    if len(findings) != 1 or findings[0]['kind'] != 'missing_paper' or edge.valid.mean() >= .67:
        return False
    start, stop = findings[0]['span_px']
    margin = round(3 * ppm)
    if stop - start > 3 * ppm or start < 2 * margin or stop + 2 * margin >= len(edge.depth):
        return False
    x = np.arange(start - 2 * margin, stop + 2 * margin + 1)
    y = edge.depth[x]
    line = np.polyval(np.polyfit(x, y, 1), x)
    return bool(np.quantile(abs(y - line), .95) <= .075 * ppm)


def stable_gap(columns, inkline, length, cut_line, ppm, *, sparse=False, max_drift_mm=.63):
    """Fit a near-parallel line and require evidence distributed along the side."""
    if len(columns)<20:
        return None
    gap=cut_line[columns]-inkline
    x=columns.astype('float32')
    values=np.column_stack((x,gap)).astype('float32')
    vx,vy,xx,yy=cv.fitLine(values,cv.DIST_HUBER,0,.01,.01).ravel()
    if abs(vx)<1.e-5:
        return None
    fit=yy+(vy/vx)*(np.arange(length)-xx)
    residual=np.abs(fit[columns]-gap)
    support=residual<.16*ppm
    if support.mean()<(.70 if sparse else .76):
        return None
    bands=np.histogram(columns[support],bins=np.linspace(0,length,9))[0]
    if np.count_nonzero(bands>=5)<(4 if sparse else 7):
        return None
    if np.ptp(fit)>max_drift_mm*ppm or np.quantile(fit,.07)<.14*ppm:
        return None
    return fit


def paper_room(edge, image, source, turn, ppm, *, wider_fit=False):
    """Use the closest supported raw boundary along the whole straight side."""
    from scan_loose_maxi_geometry import measure_edge
    raw,covered,pad=source
    length=len(edge.depth)
    x=np.arange(length)
    core=(x>=2.1*ppm)&(x<length-2.1*ppm)
    line=np.polyval(np.polyfit(x[core],edge.depth[core],1),x)
    if np.quantile(abs(line[core]-edge.depth[core]),.98)>.115*ppm:
        return None
    steps = np.flatnonzero(np.diff(np.r_[False, core & (abs(line-edge.depth)>.18*ppm), False]))
    if len(steps) and np.max(steps[1::2]-steps[::2])>.42*ppm:
        return None
    if np.ptp(line[core])>.70*ppm:
        return None
    measures=[]
    max_drift_mm=.85 if wider_fit else .63
    observed=edge.columns[edge.valid]
    independent=stable_gap(observed,edge.depth[observed]+edge.offsets[edge.valid],length,line,ppm,
                           sparse=True,max_drift_mm=max_drift_mm)
    if independent is not None:
        measures.append(independent)
    for chromatic in (False,True):
        try:
            seen,raw_depth,_=measure_edge(raw,image[:,:,3],turn,pad,ppm,chromatic=chromatic,source_coverage=covered)
        except ValueError:
            continue
        wide=stable_gap(seen,raw_depth,length,line,ppm,max_drift_mm=max_drift_mm)
        if wide is not None:
            measures.append(wide)
    if len(measures)<2:
        return None
    # A skewed source edge can be farther from the old cut at one end.
    # Require the profile and both colour fits to agree before trusting it.
    if wider_fit and (len(measures)!=3 or np.quantile(np.ptp(measures,axis=0),.95)>.12*ppm):
        return None
    room=np.min(measures,axis=0)
    return line,room


def adjacent_card_lines(paper, ppm):
    """Continue the neighbouring cuts through a short new strip."""
    positions=np.arange(paper.shape[0])
    near=(positions>=round(.9*ppm)) & (positions<=round(10*ppm)) & paper.any(axis=1)
    if np.count_nonzero(near)<max(12,round(6*ppm)):
        return None
    y=positions[near]
    profiles=(paper[near].argmax(axis=1),paper.shape[1]-1-paper[near,::-1].argmax(axis=1))
    fits=[np.polyfit(y,values,1) for values in profiles]
    if any(abs(fit[0])>.05 or np.quantile(abs(values-np.polyval(fit,y)),.95)>.115*ppm
           for fit,values in zip(fits,profiles)):
        return None
    return fits


def extend_outline(image, source, line, turn, *, corner_ppm=None, preserve_frame=False):
    """Reveal only registered source pixels beside an already proven straight side."""
    raw,covered,pad=source
    stage=cv.copyMakeBorder(image,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=(0,0,0,0))
    view=np.rot90(stage,turn)
    aligned=np.rot90(raw,turn)
    present=np.rot90(covered,turn)
    alpha=view[:,:,3]
    paper=np.rot90(image[:,:,3]>=128,turn)
    valid_columns=paper.any(axis=0)
    columns=np.flatnonzero(valid_columns)+pad
    depth=paper.argmax(axis=0)[valid_columns].astype('float32')
    y=np.arange(-pad,view.shape[0]-pad,dtype='float32')[:,None]
    actual=line[valid_columns]
    desired=np.rint(np.clip(y-actual+.5,0,1)*255).astype(np.uint8)
    # Limit new pixels to the strip beside this straight cut. Preserve all
    # old ink and original opacity along the opposite and neighbouring sides.
    exposed=(y<=depth+.5)&(desired>alpha[:,columns])
    rows,idx=np.nonzero(exposed)
    cols=columns[idx]
    opacity=desired[rows,idx]
    if corner_ppm is not None:
        limits=adjacent_card_lines(paper,corner_ppm)
        if limits is None:
            return None
        left,right=(np.polyval(fit,rows-pad) for fit in limits)
        x=cols-pad
        # The neighbouring sides may already have been extended at an angle.
        # Clip only the newly revealed pixels to those two continued lines.
        cap=np.uint8(np.rint(255*np.clip(np.minimum(x-left,right-x)+.5,0.,1.)))
        opacity=np.minimum(opacity,cap)
        keep=opacity>alpha[rows,cols]
        rows,cols,opacity=rows[keep],cols[keep],opacity[keep]
    if not len(rows) or not present[rows,cols].all():
        return None
    view[rows,cols,:3]=aligned[rows,cols]
    alpha[rows,cols]=opacity
    visible=stage[:,:,3]>=128
    yy=np.flatnonzero(visible.any(axis=1))
    xx=np.flatnonzero(visible.any(axis=0))
    top, bottom = int(yy[0]), int(yy[-1]) + 1
    left, right = int(xx[0]), int(xx[-1]) + 1
    if preserve_frame:
        top, left = min(top, pad), min(left, pad)
        bottom, right = max(bottom, pad + image.shape[0]), max(right, pad + image.shape[1])
    return stage[top:bottom,left:right].copy(),(pad-left,pad-top)


def straight_card_step(depth, ppm):
    """Find a short transition between two stable runs, away from the corners."""
    distance = round(1.2*ppm)
    sample = round(2.4*ppm)
    corner = round(5*ppm)
    if len(depth) <= 2*(corner+sample):
        return None
    change = np.abs(depth[distance:]-depth[:-distance])
    places = np.flatnonzero(change >= .20*ppm)
    for cluster in np.split(places,np.flatnonzero(np.diff(places)>distance)+1):
        if not len(cluster):
            continue
        start, stop = cluster[0], cluster[-1]+distance+1
        if stop-start > 2.5*ppm or start < corner+sample or stop > len(depth)-corner-sample:
            continue
        first, second = depth[start-sample:start], depth[stop:stop+sample]
        a, b = np.median(first), np.median(second)
        if (.20*ppm <= abs(a-b) <= .74*ppm and
                max(np.quantile(abs(first-a),.9),np.quantile(abs(second-b),.9)) <= .07*ppm):
            return int(start),int(stop)
    return None


def repair_confirmed_card_step(path, scans, dpi, audit, *, excluded=(), card_back=False):
    """Continue a card's cut only when the TIFF confirms a single paper edge."""
    from dataclasses import replace
    from scan_paper_face import loose_sheet_outline, pale_fold_line

    ppm = float(dpi or 0.)/25.4
    if len(scans) != 1 or not 5 <= ppm <= 78:
        return audit
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8
            or image.shape[0]*image.shape[1] > 35_000_000):
        return audit
    opaque = image[:,:,3] >= 128
    repairs = []
    for turn, side in enumerate(SIDES):
        if side in excluded:
            continue
        depth = np.rot90(opaque,turn).argmax(axis=0)
        step = straight_card_step(depth,ppm)
        if step is None:
            continue
        cv.setRNGSeed(1)
        edges,source = observations(image,scans,ppm,revision=True)
        if source is None:
            continue
        edge = edges[turn]
        # Use a flat measuring reference so the step itself cannot guide the
        # fit. Both fits still use the registered raw pixels.
        seed = np.full(len(depth),np.median(depth))
        offsets = edge.offsets+edge.depth[edge.columns]-seed[edge.columns]
        reference = replace(edge,depth=seed,offsets=offsets)
        evidence = paper_room(reference,image,source,turn,ppm)
        face = loose_sheet_outline(source,reference,turn,ppm)
        fold = None
        if evidence is not None and face is not None:
            line,room = evidence
            if np.max(abs(line-room-face)) > .24*ppm or np.ptp(face) > .32*ppm:
                continue
            # Continue both straight runs with the same fractional pixel phase.
            inside = max(np.max(face),np.max(line-room))
            cut = np.full(len(depth),np.ceil(inside+.5)-.5)
        elif card_back and evidence is not None:
            fold = pale_fold_line(source,reference,turn,ppm)
            if fold is None or np.ptp(fold) > .55*ppm:
                continue
            outer, room = evidence
            # Never follow the exposed layer through a step. Both the
            # paper-room measurement and the pale face must locate this fold.
            if np.max(abs(fold-(outer-room))) > .20*ppm:
                continue
            cut = fold+.18*ppm
        else:
            continue
        guard = round(2.2*ppm)
        gap = (depth-cut)[guard:-guard]
        if np.min(gap) < 0 or np.max(gap) > .86*ppm or np.max(gap) < .20*ppm:
            continue
        extension = extend_outline(image,source,cut,turn,corner_ppm=ppm)
        if extension is None:
            continue
        candidate,_ = extension
        corrected = candidate[:,:,3] >= 128
        if straight_card_step(np.rot90(corrected,turn).argmax(axis=0),ppm) is not None:
            continue
        cv.setRNGSeed(1)
        after,_ = observations(candidate,scans,ppm)
        if after is None:
            continue
        checked = assessment(after,ppm,excluded)
        before_kinds = {(f['side'],f['kind']) for f in audit.get('findings', ()) if not f.get('within_tolerance')}
        if any((f['side'],f['kind']) not in before_kinds
               for f in checked['findings'] if not f.get('within_tolerance')):
            continue
        if {f['side'] for f in checked['unmeasured']} - {f['side'] for f in audit.get('unmeasured', ())}:
            continue
        if fold is not None:
            if any(item['side']==side for item in checked['unmeasured']+checked['findings']):
                continue
            confirmed = dict(side=side,basis='pale frontmost fold confirmed in the scan',
                             span_px=[guard,len(depth)-guard-1])
            checked['confirmed_sections'] = [*audit.get('confirmed_sections',()),confirmed]
        repairs.append(dict(side=side,kind='straight_paper_step',depth_mm=round(float(np.max(gap))/ppm,3)))
        image,opaque = candidate,corrected
        audit = dict(audit, **checked)
    if repairs:
        save(Path(path),image,False)
        audit.update(repaired=[*audit.get('repaired', []),*repairs],
                     size_mm=[round(pixels/ppm,1) for pixels in image.shape[1::-1]])
    return audit


def envelope(depths, shape, pad):
    cover = None
    for turn, depth in enumerate(depths):
        height = shape[turn%2]
        padded = np.pad(depth.astype('float32'),pad,mode='edge')
        plane = np.arange(-pad,height+pad,dtype='float32')[:,None]-padded
        plane += .5
        np.clip(plane,0.,1.,out=plane)
        plane *= 256.
        np.minimum(plane,255.,out=plane)
        side = np.rot90(plane.astype(np.uint8),-turn)
        if cover is None:
            cover = side.copy()
        else:
            np.minimum(cover,side,out=cover)
    return cover


def repair(image, raw, covered, edges, findings, pad, ppm, *, use_normal_offset=False,
           trim_limit=None, card_back=False, maxi_print=None):
    # measure_edge takes opacity, not the thresholded boolean mask.
    alpha=image[:,:,3]
    findings_by_side = [[f for f in findings if f['turn'] == turn] for turn in range(len(edges))]
    if card_back:
        for turn in (0, 2):
            if isolated_card_extension(edges[turn], findings_by_side[turn], ppm):
                findings_by_side[turn] = []
    depths=[measured_outline(raw,covered,alpha,edge,turn,findings_by_side[turn],pad,ppm,
                             use_normal_offset=use_normal_offset)
            for turn,edge in enumerate(edges)]
    if maxi_print is not None:
        from scan_maxi_print import preserve_print
        for turn in (0, 2):
            if any(f['kind'] != 'missing_paper' for f in findings_by_side[turn]):
                continue
            depths[turn], notes = preserve_print(raw, covered, turn, depths[turn], pad, ppm)
            maxi_print.extend(notes)
        if not maxi_print:
            return None
        if not findings:
            from scan_maxi_print import reveal_strokes
            return reveal_strokes(image, raw, covered, pad, edges, depths)
    old=[e.depth.astype('float32') for e in edges]
    changed=[not np.array_equal(a,b) for a,b in zip(depths,old)]
    if not any(changed):
        return None
    if changed[0] or changed[2]:
        # A horizontal flap hides the old vertical edge in some rows.
        # Extend only a measured straight side through those rows. Otherwise
        # the reference's first opaque column would reintroduce a step.
        for side in (1,3):
            guide=old[side];u=np.arange(len(guide))
            inner=(u>=.16*len(guide))&(u<=.84*len(guide))
            slope,origin=np.polyfit(u[inner],guide[inner],1)
            expected=slope*u+origin
            edge=edges[side];x=edge.columns[edge.valid]
            evidence=edge.depth[x]+edge.offsets[edge.valid]
            if (edge.valid.mean()<.77 or np.quantile(abs(guide[inner]-expected[inner]),.95)>.12*ppm
                    or np.quantile(abs(evidence-np.median(evidence-expected[x])-expected[x]),.9)>.15*ppm):
                continue
            old[side]=expected
            if not changed[side]:depths[side]=expected
    if trim_limit is not None:
        side,limit=trim_limit
        turn=SIDES.index(side)
        if np.max(edges[turn].depth-depths[turn]) > limit:
            return None
    original = envelope(old,image.shape[:2],pad)
    revised = envelope(depths,image.shape[:2],pad)
    added = (revised > original) & covered
    removed = revised < original
    stage = cv.copyMakeBorder(image,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=(0,0,0,0))
    alpha = stage[:,:,3]
    alpha[removed] = np.minimum(alpha[removed],revised[removed])
    reveal = added & (alpha < revised)
    stage[reveal,:3] = raw[reveal]
    alpha[reveal] = revised[reveal]
    for turn,active in enumerate(changed):
        if not active:
            continue
        # Clear old alpha outside the new line even where the old measured
        # envelope was already transparent. A thin fringe can sit there.
        rotated=np.rot90(alpha,turn)
        columns=np.flatnonzero(abs(depths[turn]-edges[turn].depth)>.08)+pad
        if turn in (1,3):
            columns=np.arange(rotated.shape[1])
        profile=np.pad(depths[turn].astype('float32'),pad,mode='edge')[columns]
        rows=np.arange(-pad,rotated.shape[0]-pad,dtype='float32')[:,None]
        stop=np.uint8(np.rint(255*np.clip(rows-profile+.5,0.,1.)))
        rotated[:,columns]=np.minimum(rotated[:,columns],stop)
    visible = alpha >= 128
    rows = np.flatnonzero(visible.any(axis=1))
    cols = np.flatnonzero(visible.any(axis=0))
    if not len(rows):
        return None
    return stage[rows[0]:rows[-1]+1,cols[0]:cols[-1]+1].copy()


def observations(image, sources, ppm, *, revision=False, registration=None, border_mm=2.6):
    pad=round(border_mm*ppm)
    h,w=image.shape[:2]
    size=(w+2*pad,h+2*pad)
    mask=image[:,:,3]>=128
    gray=cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    readings=[]
    first=None
    for source in sources:
        raw=cv.imread(str(source),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        frame=register_paper(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,mask)
        if frame is None:
            continue
        place=np.float64([[1,0,pad],[0,1,pad],[0,0,1]])@frame
        aligned=cv.warpPerspective(raw,place,size,flags=cv.INTER_CUBIC)
        covered=cv.warpPerspective(np.ones(raw.shape[:2],np.uint8),place,size,flags=cv.INTER_NEAREST)>0
        palette=backing_palette(raw)
        readings.append([measure_side(aligned,covered,mask,i,pad,ppm,palette) for i in range(4)])
        if revision and len(sources)==1:
            first=(aligned,covered,pad)
            if registration is not None:
                registration.append(frame)
    return merge_edge_readings(readings,ppm),first


def merge_edge_readings(readings, ppm):
    if not readings:
        return None
    edges=readings[0]
    contested = [np.zeros_like(edge.valid) for edge in edges]
    for other in readings[1:]:
        for target, new, conflict in zip(edges, other, contested):
            both=target.valid & new.valid
            conflict |= both & (abs(target.offsets-new.offsets)>.23*ppm)
            unseen=~target.valid & new.valid
            for key in ('offsets','backing','paper'):
                getattr(target,key)[unseen]=getattr(new,key)[unseen]
            target.valid=(target.valid|new.valid)&~conflict
    return edges


def score(audit):
    return sum((f['span_px'][1]-f['span_px'][0])*f['depth_mm'] for f in audit['findings'])


def printed_card_room(data, turn, line, room, ppm):
    """Distinguish the printed face from the smooth shadow beside it."""
    from kartonnen_single import textured_shadow_boundary

    raw,covered,pad=data
    columns=np.arange(len(line))
    outside=round(2.35*ppm)
    depth=round(5.2*ppm)
    y=(line+pad-outside)[None,:]+np.arange(depth)[:,None]
    x=np.broadcast_to(columns+pad,y.shape)
    x,y=np.float32(x),np.float32(y)
    available=cv.remap(np.uint8(np.rot90(covered,turn)),x,y,cv.INTER_NEAREST)>0
    central=slice(round(.06*len(line)),round(.94*len(line)))
    if available[:,central].mean()<.98:
        return room
    band=cv.remap(np.rot90(raw,turn),x,y,cv.INTER_CUBIC)
    boundary=textured_shadow_boundary(band,ppm)
    if boundary is None:
        return room
    face=outside-np.polyval(boundary[0],columns)
    gap=room-face
    if np.quantile(gap,.1)>.24*ppm and np.quantile(gap,.95)<1.2*ppm:
        return np.minimum(room,face)
    return room


def recover_straight_card_side(image, edges, data, scans, ppm, audit, excluded, *,
                               trim_limit=None, restored_sides=(), allow_wider_fit=False, preserve_corners=False):
    """Restore a continuous strip on a cardboard sleeve when both measurements agree."""
    for turn, edge in enumerate(edges):
        side=SIDES[turn]
        if side in restored_sides:
            continue
        losses = [f for f in audit['findings'] if f['turn']==turn and f['kind']=='missing_paper']
        if sum(f['span_px'][1]-f['span_px'][0] for f in losses)<.42*len(edge.depth):
            continue
        support = paper_room(edge,image,data,turn,ppm)
        wider = support is None and allow_wider_fit
        if wider:
            support = paper_room(edge,image,data,turn,ppm,wider_fit=True)
        if support is None:
            continue
        line,room = support
        printable = printed_card_room(data,turn,line,room,ppm)
        shadow = printable is not room
        # A confirmed texture boundary is already past the smooth shadow.
        # The outer paper fit needs more clearance for that uncertain band.
        clearance = .11 if shadow else .18
        extension = printable-clearance*ppm
        if trim_limit is not None and side==trim_limit[0] and np.max(extension)>trim_limit[1]:
            continue
        minimum = .24 if shadow else .32 if wider else .45
        if not (minimum*ppm<=np.min(extension) and np.max(extension)<=1.45*ppm):
            continue
        fixed = extend_outline(image,data,line-extension,turn,corner_ppm=ppm if preserve_corners else None)
        if fixed is None:
            continue
        pixels,_ = fixed
        if preserve_corners:
            cv.setRNGSeed(1)
        after,_ = observations(pixels,scans,ppm)
        if after is None:
            continue
        checked = assessment(after,ppm,excluded)
        remaining=[f for f in checked['findings'] if f['turn']==turn and not f.get('within_tolerance')]
        # A local missing-paper warning can still refer to the outside of
        # the shadow. Keep that warning, even when the new print boundary
        # has removed the long, confirmed loss.
        if any(f['kind']!='missing_paper' for f in remaining):
            continue
        if remaining and (not shadow or sum(f['span_px'][1]-f['span_px'][0] for f in remaining)>.15*len(edge.depth)):
            continue
        before_types={(f['side'],f['kind']) for f in audit['findings']}
        if (score(checked)>=score(audit)-.65*score({'findings':losses})
                or any((f['side'],f['kind']) not in before_types for f in checked['findings'])):
            continue
        if wider and ({f['side'] for f in checked['unmeasured']} - {f['side'] for f in audit['unmeasured']}):
            continue
        checked['repaired']=losses
        checked['card_edge_restored_mm']={'side':side,'range':[round(float(t/ppm),2)
                                          for t in (np.min(extension),np.max(extension))]}
        return pixels,checked
    return None


def recover_card_back_edges(image, edges, data, scans, ppm, audit, excluded, *, trim_limit=None):
    """Keep registering the exported back when independent sides need repair."""
    repairs, restored = [], []
    for _ in SIDES:
        options=dict(trim_limit=trim_limit,restored_sides={item['side'] for item in restored},preserve_corners=True)
        candidate = recover_straight_card_side(image,edges,data,scans,ppm,audit,excluded,**options)
        if candidate is None:
            candidate = recover_straight_card_side(image,edges,data,scans,ppm,audit,excluded,allow_wider_fit=True,**options)
        if candidate is None:
            break
        image,audit = candidate
        repairs.extend(audit['repaired'])
        restored.append(audit['card_edge_restored_mm'])
        if not audit['findings']:
            break
        # The crop origin moved. Register the source again before making
        # another cut, so an already accepted edge stays in its own place.
        cv.setRNGSeed(1)
        edges,data = observations(image,scans,ppm,revision=True)
        if data is None:
            break
    if audit['unmeasured'] and not any(not f.get('within_tolerance') for f in audit['findings']):
        if restored:
            cv.setRNGSeed(1)
            edges, data = observations(image, scans, ppm, revision=True)
        if data is not None:
            pale = recover_pale_card_edge(image, edges, data, scans, ppm, audit, excluded, trim_limit)
            if pale is not None:
                image, audit = pale
                repairs.extend(audit['repaired'])
    if not restored:
        return (image, audit) if repairs else None
    audit['repaired']=repairs
    audit['card_edges_restored_mm']=restored
    return image,audit


def recover_pale_card_edge(image, edges, data, scans, ppm, audit, excluded, trim_limit):
    from scan_paper_face import pale_card_face_outline

    for side in dict.fromkeys(item['side'] for item in audit['unmeasured']):
        if side in excluded or (trim_limit is not None and side == trim_limit[0]):
            continue
        turn = SIDES.index(side)
        edge = edges[turn]
        outline = pale_card_face_outline(data, edge, turn, ppm)
        if outline is None:
            continue
        # At a corner, the first opaque pixel can lie on the adjacent edge.
        guard = round(2.2 * ppm)
        amount = float(np.max((edge.depth - outline)[guard:-guard]))
        if not .22 * ppm <= amount <= 1.15 * ppm:
            continue
        candidate = extend_outline(image, data, outline, turn, corner_ppm=ppm)
        if candidate is None:
            continue
        fixed, _ = candidate
        cv.setRNGSeed(1)
        after_edges, _ = observations(fixed, scans, ppm)
        if after_edges is None:
            continue
        after = assessment(after_edges, ppm, excluded)
        if after['status'] == 'verified':
            change = dict(side=side, kind='pale_face_after_shadow',
                          depth_mm=round(amount/ppm, 3))
            return fixed, dict(after, repaired=[change])
    return None


def recover_loose_sheet_edges(image, edges, data, scans, ppm, audit, excluded):
    """Restore only the measured missing strips around a flat printed sheet."""
    from scan_paper_face import loose_sheet_outline

    repairs = []
    for turn, side in enumerate(SIDES):
        losses = [item for item in audit['findings']
                  if item['side'] == side and item['kind'] == 'missing_paper']
        if not losses:
            continue
        edge = edges[turn]
        outline = loose_sheet_outline(data, edge, turn, ppm)
        if outline is None or np.max(edge.depth - outline) > 1.45 * ppm:
            continue
        if any(np.quantile(edge.depth[a:b+1] - outline[a:b+1], .1) < .23 * ppm
               for a, b in (item['span_px'] for item in losses)):
            continue
        candidate = extend_outline(image, data, outline, turn, corner_ppm=ppm)
        if candidate is None:
            continue
        fixed, _ = candidate
        cv.setRNGSeed(1)
        after_edges, after_source = observations(fixed, scans, ppm, revision=True)
        if after_source is None:
            continue
        after = assessment(after_edges, ppm, excluded)
        prior = {(item['side'], item['kind']) for item in audit['findings']}
        if (any(item['side'] == side or (item['side'], item['kind']) not in prior
                for item in after['findings'] if not item.get('within_tolerance'))
                or ({item['side'] for item in after['unmeasured']}
                    - {item['side'] for item in audit['unmeasured']})):
            continue
        repairs.extend(losses)
        image, edges, data, audit = fixed, after_edges, after_source, after
    if not repairs:
        return None
    return image, dict(audit, repaired=repairs)


def correct_printed_face(image, edges, data, scans, ppm, audit, excluded, *, front_of_card=False, front_of_maxi=False,
                         trimmed_edge=None):
    """Use direct evidence for a printed face when the outer contrast is misleading."""
    from scan_paper_face import bevel_backing_cut, clipped_face_extension, face_trim, printed_rule_outline

    before={(f['side'],f['kind']) for f in audit['findings'] if not f.get('within_tolerance')}
    for turn, edge in enumerate(edges):
        side=SIDES[turn]
        if side in excluded or (trimmed_edge is not None and side==trimmed_edge.get('side')):
            continue
        findings=[f for f in audit['findings'] if f['side']==side and not f.get('within_tolerance')]
        missing=[f for f in findings if f['kind']=='missing_paper']
        if front_of_card and sum(f['span_px'][1]-f['span_px'][0] for f in missing)>=.18*len(edge.depth):
            support=paper_room(edge,image,data,turn,ppm)
            if support is not None:
                outline=clipped_face_extension(data,edge,turn,support[1],ppm)
                candidate=extend_outline(image,data,outline,turn) if outline is not None else None
                if candidate is not None:
                    fixed,_=candidate
                    rechecked,_=observations(fixed,scans,ppm)
                    if rechecked is not None:
                        after=assessment(rechecked,ppm,excluded)
                        if (not any((f['side'],f['kind']) not in before for f in after['findings']
                                    if not f.get('within_tolerance'))
                                and score(after)<score(audit)-.35*score({'findings':missing})):
                            after['repaired']=missing
                            after['printed_face_repair']={'side':side,'kind':'preserved_print',
                                                          'maximum_mm':round(float(np.max(edge.depth-outline))/ppm,3)}
                            return fixed,after
        uncertain=any(f['side']==side for f in audit['unmeasured'])
        if front_of_maxi and turn in (1,3) and uncertain:
            outline=printed_rule_outline(image,data,edge,turn,ppm)
            restored=extend_outline(image,data,outline,turn) if outline is not None else None
            if restored is not None:
                fixed,_=restored
                rechecked,_=observations(fixed,scans,ppm)
                if rechecked is not None:
                    after=assessment(rechecked,ppm,excluded)
                    still_uncertain=any(f['side']==side for f in after['unmeasured'])
                    if not still_uncertain and not any((f['side'],f['kind']) not in before
                                                       for f in after['findings'] if not f.get('within_tolerance')):
                        after['repaired']=[{'side':side,'kind':'preserved_printed_rule'}]
                        after['printed_face_repair']={'side':side,'kind':'preserved_printed_rule',
                                                      'maximum_mm':round(float(np.max(edge.depth-outline))/ppm,3)}
                        return fixed,after
        if not (any(f['kind']=='retained_backing' for f in findings) or (not missing and uncertain)):
            continue
        for finding in findings:
            if finding['kind']!='retained_backing':
                continue
            corner=bevel_backing_cut(image,edges,data,finding,ppm)
            if corner is None:
                continue
            fixed,adjacent=corner
            rechecked,_=observations(fixed,scans,ppm)
            if rechecked is None:
                continue
            after=assessment(rechecked,ppm,excluded)
            if score(after)>=score(audit) or any((f['side'],f['kind']) not in before
                                                  for f in after['findings'] if not f.get('within_tolerance')):
                continue
            after['repaired']=[finding]
            after['printed_face_repair']={'side':adjacent,'kind':'preserved_bevel'}
            return fixed,after
        measured=face_trim(data,edge,turn,ppm)
        if measured is None:
            continue
        amount,basis=measured
        view=np.rot90(image,turn)
        fixed=np.rot90(view[amount:],-turn).copy()
        rechecked,_=observations(fixed,scans,ppm)
        if rechecked is None:
            continue
        after=assessment(rechecked,ppm,excluded)
        new=[f for f in after['findings'] if not f.get('within_tolerance') and (f['side'],f['kind']) not in before]
        # The older contrast test may still see the start of the scanner
        # shadow as the edge. A new measurement can disagree by the distance
        # we just trimmed, but must not indicate a separate, deeper loss.
        if any(f['side']!=side or f['kind']!='missing_paper'
               or f['depth_mm']-amount/ppm > MISSING_PAPER_MM for f in new):
            continue
        after['repaired']=[{'side':side,'kind':'trimmed_face_shadow','depth_mm':round(amount/ppm,3)}]
        after['printed_face_repair']={'side':side,'kind':'removed_shadow','pixels':amount,'basis':basis}
        return fixed,after
    return None


def recover_measured_card_face(image, scans, ppm, audit, excluded, trimmed_edge):
    """Restore a confirmed printed face and measure it again in the resulting PNG."""
    from scan_paper_face import measured_card_face

    pending = {item['side'] for item in audit['findings'] if item['kind']=='missing_paper'}
    pending.difference_update(excluded)
    if trimmed_edge:
        pending.discard(trimmed_edge.get('side'))
    face_repair = audit.get('printed_face_repair') or {}
    if face_repair.get('kind') == 'removed_shadow':
        pending.discard(face_repair.get('side'))
    repairs = []
    for turn,side in enumerate(SIDES):
        if side not in pending:
            continue
        cv.setRNGSeed(1)
        edges,source = observations(image,scans,ppm,revision=True,border_mm=4.2)
        if source is None:
            break
        edge = edges[turn]
        measured = measured_card_face(source,edge,turn,ppm)
        if measured is None:
            continue
        face,positions,supported = measured
        outline = face+.18*ppm
        amount = (edge.depth[positions]-outline[positions])/ppm
        if np.min(amount) < -.19 or np.max(amount) > 3.05:
            continue
        losses = [item for item in audit['findings'] if item['side']==side and item['kind']=='missing_paper']
        if not any(np.count_nonzero(supported & (amount>=.23)
                                    & (positions>=a-1.4*ppm)&(positions<=b+1.4*ppm))>=2
                   for a,b in (item['span_px'] for item in losses)):
            continue
        candidate = extend_outline(image,source,outline,turn,corner_ppm=ppm)
        if candidate is None:
            continue
        revised,_ = candidate
        cv.setRNGSeed(1)
        edges,source = observations(revised,scans,ppm,revision=True,border_mm=4.2)
        actual = measured_card_face(source,edges[turn],turn,ppm) if source is not None else None
        if actual is None:
            continue
        line,samples,confirmed = actual
        clearance = (edges[turn].depth[samples]-line[samples])/ppm
        if np.min(clearance[confirmed]) < -.055 or np.quantile(clearance[confirmed],.96) > .36:
            continue
        checked = assessment(edges,ppm,excluded)
        before = {(f['side'],f['kind']) for f in audit['findings'] if not f.get('within_tolerance')}
        if any((f['side'],f['kind']) not in before or
               (f['side']==side and f['kind']!='missing_paper')
               for f in checked['findings'] if not f.get('within_tolerance')):
            continue
        unknown = {f['side'] for f in audit['unmeasured']}
        if {f['side'] for f in checked['unmeasured']} - unknown - {side}:
            continue
        # The base test can mistake the outside of a cast shadow for paper.
        # The raw transition at this side was measured before and after the
        # correction, including the places at which print had been omitted.
        checked['findings'] = [f for f in checked['findings']
                               if f['side']!=side or f['kind']!='missing_paper']
        checked['unmeasured'] = [f for f in checked['unmeasured'] if f['side']!=side]
        checked['status'] = ('conflict' if any(not f.get('within_tolerance') for f in checked['findings'])
                             else 'unmeasured' if checked['unmeasured'] else 'verified')
        repairs.append(dict(side=side,kind='source_measured_card_face',depth_mm=round(float(np.max(amount)),3),
                            source_coverage=round(float(confirmed.mean()),3)))
        audit = dict(audit, **checked)
        image = revised
    return image,audit,repairs


def recover_reported_print(path, scans, dpi, audit, *, excluded=(), printed_face='', card_back=False,
                           trimmed_edge=None):
    """Restore measured printed flanks without reconstructing the paper or its notches."""
    from scan_loose_maxi_geometry import fit_edge, refine_cut_to_paper

    pending = {item['side'] for item in audit.get('findings', ()) if item['kind'] == 'missing_paper'}
    uncertain = {item['side'] for item in audit.get('unmeasured', ())}
    if card_back or printed_face=='cd-cardsleeve':
        pending |= uncertain
    pending.difference_update(excluded)
    if trimmed_edge:
        pending.discard(trimmed_edge.get('side'))
    if not pending or len(scans) != 1 or not dpi:
        return audit
    ppm = dpi/25.4
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim != 3 or image.dtype != np.uint8
            or not 5 <= ppm <= 78 or image.shape[0]*image.shape[1] > 35_000_000):
        return audit
    opaque = image.shape[2] == 3
    if opaque:
        image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    cv.setRNGSeed(1)
    edges, source = observations(image, scans, ppm, revision=True)
    if source is None:
        return audit
    repaired = []
    original_repairs = audit.get('repaired', [])
    for turn, side in enumerate(SIDES):
        if side not in pending:
            continue
        edge = edges[turn]
        losses = [item for item in audit.get('findings', ())
                  if item['side'] == side and item['kind'] == 'missing_paper']
        outline = None
        reference = edge.depth
        shaped = False
        if losses:
            x = np.arange(0, len(edge.depth), max(1, round(.16*ppm)))
            try:
                fitted, info = fit_edge(x, edge.depth[x], len(edge.depth), ppm,
                                        allow_notches=printed_face == 'cd-maxi' and turn in (0, 2), near_corner=True)
            except ValueError:
                continue
            raw, coverage, pad = source
            # Start from continuous rails and shoulders. The integer alpha
            # boundary from the exported PNG already contains pixel steps.
            current = np.pad(fitted, pad, mode='edge')
            recovered = refine_cut_to_paper(raw, coverage, turn, current, info, pad, ppm,
                                            protect_print=True, max_shift_mm=.90)
            if recovered is not None:
                contour, details = recovered
                outline = contour[pad:pad+len(edge.depth)]
                reference = fitted
                shaped = bool(info['ends'] and details.get('refitted_shoulders'))
        elif card_back and side in uncertain:
            from scan_paper_face import loose_sheet_outline

            support = paper_room(edge, image, source, turn, ppm)
            outline = loose_sheet_outline(source, edge, turn, ppm) if support is not None else None
            if outline is not None:
                line, room = support
                if (np.max(abs((line-room)-outline)) > .24*ppm
                        or np.min(edge.depth-outline) < .24*ppm):
                    outline = None
        if outline is None:
            continue
        if card_back:
            # A strong outward colour transition can be the beginning of a
            # cast shadow. Check the texture transition to the printed face.
            room = reference-outline
            printable = printed_card_room(source,turn,reference,room,ppm)
            if printable is not room:
                outline = np.maximum(outline,reference-printable+.065*ppm)
        depth_mm = float(np.max(reference-outline))/ppm
        if depth_mm < .24:
            continue
        # A rebuilt shoulder carries its own source measurements. A straight
        # sheet needs continuation of the adjacent sides through both corners.
        extension = extend_outline(image, source, outline, turn, corner_ppm=None if shaped else ppm)
        if extension is None:
            continue
        candidate, _ = extension
        cv.setRNGSeed(1)
        after_edges, after_source = observations(candidate, scans, ppm, revision=True)
        if after_source is None:
            continue
        checked = assessment(after_edges, ppm, excluded)
        before_kinds = {(f['side'],f['kind']) for f in audit.get('findings', ()) if not f.get('within_tolerance')}
        if any((f['side'], f['kind']) not in before_kinds or f['side'] == side
               for f in checked['findings'] if not f.get('within_tolerance')):
            continue
        remaining_uncertain = {f['side'] for f in checked['unmeasured']}
        if remaining_uncertain - uncertain - ({side} if losses else set()):
            continue
        if not losses and side in remaining_uncertain:
            continue
        repaired.append(dict(side=side,kind='source_measured_print',depth_mm=round(depth_mm,3)))
        image, edges, source = candidate, after_edges, after_source
        audit = dict(audit, **checked)
        audit.update(repaired=[*original_repairs,*repaired], measured_print_restoration=repaired.copy())
        uncertain = remaining_uncertain
    if printed_face == 'cd-cardsleeve':
        image,audit,faces = recover_measured_card_face(image,scans,ppm,audit,excluded,trimmed_edge)
        if faces:
            repaired.extend(faces)
            audit['repaired'] = [*original_repairs,*repaired]
            audit['measured_card_face_restoration'] = faces
        from scan_card_print_recovery import recover_printed_card_edges

        image,audit,strips = recover_printed_card_edges(image,scans,ppm,audit,excluded,trimmed_edge,
                                                       card_back=card_back)
        if strips:
            repaired.extend(strips)
            audit['repaired'] = [*original_repairs,*repaired]
            audit['printed_strip_restoration'] = strips
    if repaired:
        save(Path(path),image,opaque)
        audit['size_mm']=[round(pixels/ppm,1) for pixels in image.shape[1::-1]]
    return audit


def verify_and_repair(path, sources, dpi, *, excluded=(), allow_repair=True, straight_card=False,
                      trimmed_edge=None, flat_cd=False, printed_face='', front=False, card_back=False,
                      loose_sheet=False):
    """Keep the original pixels unless a measured improvement passes a second audit."""
    ppm=float(dpi or 0.)/25.4
    path=Path(path)
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim!=3 or image.shape[2] not in (3,4)
            or image.dtype not in (np.uint8,np.uint16) or not 5<=ppm<=78 or min(image.shape[:2])<8*ppm):
        return dict(status='unmeasured',reason='paper image or resolution outside the supported range')
    allow_repair = allow_repair and image.dtype==np.uint8 and image.shape[0]*image.shape[1]<=35_000_000
    if image.dtype==np.uint16:
        image = np.uint8(image >> 8)
    opaque=image.shape[2]==3
    if opaque:
        image=cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    scans=tuple(dict.fromkeys(sources))
    height, width = image.shape[:2]
    square_cd = (flat_cd and allow_repair and opaque and not excluded and len(scans) == 1
                 and all(115 <= n / ppm <= 128 for n in (width, height))
                 and max(width, height) <= 1.07 * min(width, height))
    registration = [] if square_cd else None
    if printed_face:
        # Keep the measurement independent of which paper part ran first.
        cv.setRNGSeed(1)
    edges, data=observations(image,scans,ppm,revision=allow_repair,registration=registration)
    if edges is None:
        return dict(status='unmeasured',reason='too few matching print points in the source')
    audit=assessment(edges,ppm,excluded)
    if registration and data is not None and audit['status'] != 'verified':
        from scan_cd_flat_paper import source_supported_cut
        try:
            corrected = source_supported_cut(scans[0], registration[0], data, (width, height), ppm)
        except (OSError, ValueError, cv.error, np.linalg.LinAlgError):
            corrected = None
        if corrected is not None:
            fixed, checked = corrected
            save(path, cv.cvtColor(fixed, cv.COLOR_BGR2BGRA), opaque)
            return checked
    if data is None:
        return audit
    if loose_sheet and audit['findings']:
        restored = recover_loose_sheet_edges(image,edges,data,scans,ppm,audit,excluded)
        if restored is not None:
            fixed,checked=restored
            save(path,fixed,opaque)
            checked['size_mm']=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]]
            return checked
    if printed_face and (audit['findings'] or audit['unmeasured']):
        face=correct_printed_face(image,edges,data,scans,ppm,audit,excluded,
                                  front_of_card=front and printed_face=='cd-cardsleeve',
                                  front_of_maxi=front and printed_face=='cd-maxi',trimmed_edge=trimmed_edge)
        if face is not None:
            fixed,checked=face
            save(path,fixed,opaque)
            checked['size_mm']=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]]
            return checked
    if printed_face == 'cd-maxi' and not excluded and not opaque:
        # A normal safety inset can still split a fine printed motif. Check
        # the proposed contour, including any pending die-cut repairs, once.
        raw, covered, pad = data
        notes = []
        fixed = repair(image, raw, covered, edges, audit['findings'], pad, ppm, maxi_print=notes)
        if notes and fixed is not None:
            after, _ = observations(fixed, scans, ppm)
            if after is not None:
                checked = assessment(after, ppm)
                if checked['status'] == 'verified':
                    save(path, fixed, opaque)
                    checked['repaired'] = [*audit['findings'], *notes]
                    checked['size_mm'] = [round(n/ppm, 1) for n in fixed.shape[1::-1]]
                    return checked
        del fixed
    if not audit['findings'] and not card_back:
        return audit
    trim_limit=None
    if trimmed_edge and trimmed_edge.get('side') in SIDES:
        # Preserve scanner-independent clearance beyond the recovered print.
        # A new outline may recover blank stock near a deep trim, but cannot
        # bring a measured fold back into the cut.
        trim_limit=(trimmed_edge['side'], max(0.,trimmed_edge['inset_mm']-.34)*ppm)
    if straight_card:
        recover=recover_card_back_edges if card_back else recover_straight_card_side
        restored=recover(image,edges,data,scans,ppm,audit,excluded,trim_limit=trim_limit)
        if restored is not None:
            fixed,checked=restored
            save(path,fixed,opaque)
            checked['size_mm']=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]]
            return checked
    if not audit['findings']:
        return audit
    raw,covered,pad=data
    all_findings=audit['findings']
    background=[f for f in all_findings if f['kind']=='retained_backing']
    attempts=[(all_findings,False)]
    if trim_limit is not None:
        other_edges=[f for f in all_findings if f['kind']!='missing_paper' or f['side']!=trim_limit[0]]
        if other_edges and len(other_edges)<len(all_findings) and other_edges!=background:
            attempts.append((other_edges,False))
    if background and len(background)<len(all_findings):
        attempts.append((background,False))
    rounded = [f for f in all_findings if f['kind']=='rounded_notch' and not f.get('within_tolerance')]
    if rounded:
        attempts.append((rounded,True))
    before_types={(f['side'],f['kind']) for f in all_findings}
    for findings,use_normal_offset in attempts:
        fixed=repair(image,raw,covered,edges,findings,pad,ppm,use_normal_offset=use_normal_offset,
                     trim_limit=trim_limit,card_back=card_back)
        if fixed is None:
            continue
        after,_=observations(fixed,scans,ppm)
        if after is None:
            continue
        checked=assessment(after,ppm,excluded)
        # Never exchange a confirmed background strip for missing print, or
        # accept a new seam that the source can no longer confirm.
        if (score(checked) >= score(audit)-.35*score({'findings':findings})
                or any((r['side'],r['kind']) not in before_types for r in checked['findings'])
                or len(checked['unmeasured']) > len(audit['unmeasured'])):
            continue
        save(path,fixed,opaque)
        checked['repaired']=findings
        if use_normal_offset:
            checked['notch_repair']='normal_offset'
        checked['size_mm']=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]]
        return checked
    return audit


def save(path,image,opaque):
    with Image.open(path) as old:
        metadata=PngImagePlugin.PngInfo()
        for key,value in old.text.items():
            metadata.add_itxt(key,value)
        options={key:old.info[key] for key in ('icc_profile','dpi') if key in old.info}
    array=cv.cvtColor(image,cv.COLOR_BGRA2RGB if opaque and np.min(image[:,:,3])==255 else cv.COLOR_BGRA2RGBA)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.png', delete=False) as file:
        temporary=Path(file.name)
    try:
        Image.fromarray(array).save(temporary,pnginfo=metadata,**options)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
