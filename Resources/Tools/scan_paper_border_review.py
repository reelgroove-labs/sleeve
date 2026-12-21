"""Verify and, where the source supports it, repair an exported paper outline."""
from pathlib import Path
import os
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image, PngImagePlugin

from scan_paper_border import SIDES, backing_palette, measure_side
from scan_paper_registration import register_paper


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
            if difference<.14*ppm or width_b[corner]<1.35*width_a[corner]:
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
            ('missing_paper',observed & edge.paper & (edge.offsets < -.82*ppm),1.25),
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


def measured_outline(raw, covered, mask, edge, turn, findings, pad, ppm):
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
    rounding=[f for f in findings if f['kind']=='rounded_notch']
    if rounding:
        from scan_loose_maxi_geometry import rounded_shoulder
        values=original.copy()
        pixels=np.arange(len(original))
        for side,params,line,bounds,_ in notch_measurements(edge,ppm):
            _,start,run,r1,r2,_=params
            u=pixels if side=='start' else len(original)-1-pixels
            shape=np.polyval(line,pixels)+rounded_shoulder(u,params)
            margin=np.gradient(shape)
            norm=np.hypot(1.,margin)
            minimum,maximum=bounds
            # Keep the existing clearance on both confirmed straight runs.
            flange=((x>minimum-2.6*ppm)&(x<minimum-.45*ppm))|((x>maximum+.45*ppm)&(x<maximum+2.6*ppm))
            if flange.sum()<20:
                continue
            inset=np.median((original[x]-absolute)[flange])
            if not .13*ppm<=inset<=.68*ppm:
                continue
            outline=np.interp(pixels,pixels-inset*margin/norm,shape+inset/norm)
            weight=np.clip(np.minimum(pixels-minimum,maximum-pixels)/(1.1*ppm)+1.5,0,1)
            proposed=(outline-original)*weight**2*(3.-2.*weight)
            if np.max(abs(proposed))<=.44*ppm:
                values+=proposed
        return values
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


def stable_gap(columns, inkline, length, cut_line, ppm, *, sparse=False):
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
    if np.ptp(fit)>.63*ppm or np.quantile(fit,.07)<.14*ppm:
        return None
    return fit


def paper_room(edge, image, source, turn, ppm):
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
    observed=edge.columns[edge.valid]
    independent=stable_gap(observed,edge.depth[observed]+edge.offsets[edge.valid],length,line,ppm,sparse=True)
    if independent is not None:
        measures.append(independent)
    for chromatic in (False,True):
        try:
            seen,raw_depth,_=measure_edge(raw,image[:,:,3],turn,pad,ppm,chromatic=chromatic,source_coverage=covered)
        except ValueError:
            continue
        wide=stable_gap(seen,raw_depth,length,line,ppm)
        if wide is not None:
            measures.append(wide)
    if len(measures)<2:
        return None
    room=np.min(measures,axis=0)
    return line,room


def extend_outline(image, source, line, turn):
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
    if np.any(exposed & ~present[:,columns]):
        return None
    rows,idx=np.nonzero(exposed)
    if not len(rows):
        return None
    cols=columns[idx]
    view[rows,cols,:3]=aligned[rows,cols]
    alpha[rows,cols]=desired[rows,idx]
    visible=stage[:,:,3]>=128
    yy=np.flatnonzero(visible.any(axis=1))
    xx=np.flatnonzero(visible.any(axis=0))
    return stage[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1].copy(),(pad-int(xx[0]),pad-int(yy[0]))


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


def repair(image, raw, covered, edges, findings, pad, ppm):
    # measure_edge takes opacity, not the thresholded boolean mask.
    alpha=image[:,:,3]
    depths=[measured_outline(raw,covered,alpha,edge,turn,[f for f in findings if f['turn']==turn],pad,ppm)
            for turn,edge in enumerate(edges)]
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


def observations(image, sources, ppm, *, revision=False):
    pad=round(2.6*ppm)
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
    if not readings:
        return None, None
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
    return edges, first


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


def recover_straight_card_side(image, edges, data, scans, ppm, audit, excluded):
    """Restore a continuous strip on a cardboard sleeve when both measurements agree."""
    for turn, edge in enumerate(edges):
        losses = [f for f in audit['findings'] if f['turn']==turn and f['kind']=='missing_paper']
        if sum(f['span_px'][1]-f['span_px'][0] for f in losses)<.42*len(edge.depth):
            continue
        support = paper_room(edge,image,data,turn,ppm)
        if support is None:
            continue
        line,room = support
        printable = printed_card_room(data,turn,line,room,ppm)
        shadow = printable is not room
        # A confirmed texture boundary is already past the smooth shadow.
        # The outer paper fit needs more clearance for that uncertain band.
        clearance = .11 if shadow else .18
        extension = printable-clearance*ppm
        if not ((.24 if shadow else .45)*ppm<=np.min(extension) and np.max(extension)<=1.45*ppm):
            continue
        fixed = extend_outline(image,data,line-extension,turn)
        if fixed is None:
            continue
        pixels,_ = fixed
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
        checked['repaired']=losses
        checked['card_edge_restored_mm']={'side':SIDES[turn],'range':[round(float(t/ppm),2)
                                          for t in (np.min(extension),np.max(extension))]}
        return pixels,checked
    return None


def verify_and_repair(path, sources, dpi, *, excluded=(), allow_repair=True, straight_card=False):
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
    edges, data=observations(image,scans,ppm,revision=allow_repair)
    if edges is None:
        return dict(status='unmeasured',reason='too few matching print points in the source')
    audit=assessment(edges,ppm,excluded)
    if not audit['findings'] or data is None:
        return audit
    if straight_card:
        restored=recover_straight_card_side(image,edges,data,scans,ppm,audit,excluded)
        if restored is not None:
            fixed,checked=restored
            save(path,fixed,opaque)
            checked['size_mm']=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]]
            return checked
    raw,covered,pad=data
    all_findings=audit['findings']
    background=[f for f in all_findings if f['kind']=='retained_backing']
    attempts=(all_findings,background) if background and len(background)<len(all_findings) else (all_findings,)
    before_types={(f['side'],f['kind']) for f in all_findings}
    for findings in attempts:
        fixed=repair(image,raw,covered,edges,findings,pad,ppm)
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
