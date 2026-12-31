"""Recover a false dark seam at the crop boundary from two aligned partial scans."""

from pathlib import Path

import cv2 as cv
import numpy as np

from scan_paper_border_review import runs, save
from scan_paper_registration import register_paper
from scan_vinyl_face import face_profiles, physical_face


def edge_mappings(height, width):
    return (
        np.eye(3), np.array([[0, -1, width-1], [1, 0, 0], [0, 0, 1.]]),
        np.array([[-1, 0, width-1], [0, -1, height-1], [0, 0, 1.]]),
        np.array([[0, 1, 0], [-1, 0, height-1], [0, 0, 1.]]),
    )


def native_strip(raw, transform, depth, width, outside=0):
    xy = np.stack(np.meshgrid(np.arange(width), np.arange(-outside,depth)), axis=-1).astype(np.float32)
    uv = cv.perspectiveTransform(xy, transform)
    x, y = uv[:,:,0], uv[:,:,1]
    h, w = raw.shape[:2]
    valid = ((x >= 2) & (x < w-2) & (y >= 2) & (y < h-2)).all(axis=0)
    if not valid.any():
        return None
    strip = cv.remap(raw, x, y, cv.INTER_CUBIC)
    return strip, valid


def comparable_strip(final, source, valid, ppm):
    # Compare scanning exposure on the same ink well inside the suspect edge.
    reference = slice(round(1.05*ppm), round(2.45*ppm))
    difference = final.astype(np.float32)-source
    tone = np.median(difference[reference], axis=0)
    tone = cv.GaussianBlur(tone[None], (0,0), max(1.,.24*ppm))[0]
    remaining = np.median(np.abs(difference[reference]-tone), axis=(0,2))
    trusted = valid & (np.abs(tone).max(axis=1) < 34) & (remaining < 16)
    matched = np.clip(source+tone, 0, 255)
    return matched, trusted, remaining


def luminance(strip, ppm):
    light = cv.cvtColor(strip.astype(np.float32), cv.COLOR_BGR2GRAY)
    return cv.GaussianBlur(light, (0,0), max(1.,.15*ppm), sigmaY=max(.6,.026*ppm))


def shallow_overlap(final, sources, ppm):
    """Match the local exposure beside a thin stitch mark before restoring ink."""
    reach = max(3,round(.46*ppm))
    fade = max(2,round(.54*ppm))
    length = final.shape[1]
    colour = final.astype(np.float32)
    reference = slice(round(.39*ppm),round(.95*ppm))
    edge = luminance(colour,ppm)[:reach]
    observed = []
    for name,pixels,valid in sources:
        delta = colour[reference]-pixels[reference]
        tone = cv.GaussianBlur(np.median(delta,axis=0)[None],(0,0),max(1.,.48*ppm))[0]
        close = valid & (np.median(np.abs(delta-tone),axis=(0,2))<=25)
        matched = np.clip(pixels+tone,0,255)
        light = luminance(matched,ppm)
        observed.append((name,matched,close,light[:reach]-edge,
                         np.median(np.abs(delta-tone),axis=(0,2))))
    output = final.copy()
    changes = []
    positions = np.arange(length)
    for i,(name,first,valid,a,first_error) in enumerate(observed):
        for other,second,covered,b,second_error in observed[i+1:]:
            overlap = valid & covered & (positions>=4*ppm) & (positions<length-4*ppm)
            for direction in (1,-1):
                strength = np.minimum(direction*a,direction*b)
                strong = (strength>24) & overlap
                # The sliver can begin just beneath the first row as the
                # seam curves. It still has to stop close to the cut.
                where = (strong[:max(2,round(.30*ppm))].sum(axis=0)>=2)
                where &= (strength[-1]<15)
                for left,right in runs(where):
                    if right-left<round(1.0*ppm) or np.max(strength[:,left:right])<44:
                        continue
                    start,stop = max(0,left-fade-3),min(length,right+fade+3)
                    span = slice(start,stop)
                    donor = first if np.median(first_error[left:right])<=np.median(second_error[left:right]) else second
                    limit = np.maximum(0.,np.minimum(1.,1-np.maximum(left-positions[span],positions[span]-right)/fade))
                    normal = np.clip((reach+2-np.arange(reach+3))/max(3.,.20*ppm),0,1)
                    # Preserve the established tone and any real changes in the
                    # ink beyond this edge while fading onto the untouched PNG.
                    weight = normal[:,None]*limit*overlap[span]
                    residual = donor[:reach+3,span]-colour[:reach+3,span]
                    residual = direction*np.maximum(direction*residual,0.)
                    vals = colour[:reach+3,span]+residual*weight[:,:,None]
                    updated = np.uint8(np.rint(np.clip(vals,0,255)))
                    current = output[:reach+3,span]
                    result = np.maximum(current,updated) if direction>0 else np.minimum(current,updated)
                    if np.any(result!=current):
                        output[:reach+3,span] = result
                        changes.append(dict(span_px=[int(left),int(right-1)],sources=[name,other],
                                            method='matched local shading'))
    return output,changes


def repair_overlap(final, sources, ppm):
    """Use a real source strip only where two independent scans agree on the ink."""
    if len(sources) < 2:
        return final, []
    reach = max(3,round(.38*ppm))
    fade = max(2,round(.18*ppm))
    length = final.shape[1]
    margin = round(3*ppm)
    trusted_columns = (np.arange(length) >= margin) & (np.arange(length) < length-margin)
    cut_light = luminance(final,ppm)[:reach]
    observed = [(*comparable_strip(final,source,valid,ppm), name) for name,source,valid in sources]
    repaired = final.copy()
    best_weight = np.zeros(final.shape[:2], np.float32)
    marks = []
    for i, (first, valid_first, error_first, name_first) in enumerate(observed):
        for second, valid_second, error_second, name_second in observed[i+1:]:
            if not (valid_first & valid_second).any():
                continue
            first_light, second_light = luminance(first,ppm)[:reach], luminance(second,ppm)[:reach]
            extra_dark = np.minimum(first_light,second_light)-cut_light
            agree = np.abs(first_light-second_light) <= 19
            evidence = (extra_dark > 18) & agree
            evidence &= (valid_first & valid_second & trusted_columns)[None]
            # The defect begins at the cut, stays shallow, and spans a real
            # strip. A dark printed feature in either source does not qualify.
            start = evidence[:max(2,round(.1*ppm))].sum(axis=0) >= 2
            evidence &= start[None]
            evidence &= (extra_dark[-1]<12)[None]
            for left,right in runs(evidence.any(axis=0)):
                if right-left < round(1.1*ppm):
                    continue
                if float(np.max(extra_dark[:,left:right])) < 31:
                    continue
                weight=np.zeros((reach+2*fade,length),np.float32)
                active = weight[:reach,left:right]
                active[:] = np.maximum.accumulate(evidence[:reach,left:right][::-1],axis=0)[::-1]
                kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*fade+1,2*fade+1))
                weight=cv.GaussianBlur(cv.dilate(weight,kernel),(0,0),max(.6,fade/2))
                weight *= (valid_first & valid_second & trusted_columns)[None]
                take = weight > best_weight[:len(weight)]
                if not take.any():
                    continue
                blend = weight[:,:,None]
                error_a = np.median(error_first[left:right])
                error_b = np.median(error_second[left:right])
                donor = first if error_a<=error_b else second
                mixed = np.uint8(np.rint(final[:len(weight)]*(1-blend)+donor[:len(weight)]*blend))
                repaired[:len(weight)][take] = mixed[take]
                best_weight[:len(weight)][take] = weight[take]
                marks.append(dict(span_px=[int(left),int(right-1)],
                                  sources=[name_first,name_second],
                                  donor=name_first if error_a<=error_b else name_second))
    repaired,shallow = shallow_overlap(repaired,sources,ppm)
    return repaired, marks+shallow


def plain_trim(final, sources, ppm):
    """Bound a straight recut to an unprinted margin with a confirmed seam shadow."""
    reach = round(.82*ppm)
    if not sources or reach < 5 or final.shape[1] < 200*ppm or len(final) < 2.5*ppm:
        return None
    fine = cv.blur(cv.cvtColor(final, cv.COLOR_BGR2GRAY), (3, 3))
    if fine.min() < 60 or fine.max() > 220:
        return None
    light = luminance(final, ppm)
    inner = slice(round(1.05*ppm), round(1.8*ppm))
    reference = np.median(light[inner], axis=0)
    if reference.min() < 95 or np.ptp(reference) > 54:
        return None
    delta = reference - light
    # Reject thin type, light rules, corner detail or a second border.
    if delta[:reach].min() < -56 or np.max(np.abs(delta[reach:round(2.4*ppm)])) > 60:
        return None
    rim = delta[:max(2,round(.1*ppm))].mean(axis=0)
    suspect = rim > 45
    cols = np.flatnonzero(suspect)
    if not len(cols) or np.ptp(cols) > .18*len(rim) or rim.max() < 60:
        return None
    if cols[0] < .25*len(rim) or cols[-1] > .75*len(rim):
        return None
    # The dark area must be connected to the outside and fade into the
    # same flat field. Isolated strokes anywhere on the side veto a cut.
    if np.any(delta[:reach] > np.maximum(0,rim)+30):
        return None
    # A cast shadow at the join loses saturation. Confirm a continuous
    # ink colour behind it and exclude a dark design or a printed rule.
    field = np.median(final[inner], axis=0).astype(np.float32)
    hue = field - field.mean(axis=1, keepdims=True)
    typical = np.median(hue, axis=0)
    if np.linalg.norm(typical) < 40 or np.min(hue @ typical) < .35 * (typical @ typical):
        return None
    hot = rim > 50
    if hot.sum() < 3*ppm:
        return None
    outer = final[:max(2, round(.1*ppm))].mean(axis=0)
    if np.median(np.ptp(outer[hot], axis=1)) > .55*np.median(np.ptp(field[hot], axis=1)):
        return None
    for name, source, valid in sources:
        matched, trusted, _ = comparable_strip(final, source, valid, ppm)
        confirmed = trusted & (luminance(matched,ppm)[0] - light[0] > 28)
        if not confirmed[hot].all():
            continue
        depth = np.flatnonzero((delta[:reach, suspect] > 20).any(axis=1))
        if not len(depth) or depth[-1] + 2 > reach:
            continue
        return dict(method='straight shadow trim', pixels=int(depth[-1])+2,
                    sources=[name],span_px=[int(cols[0]),int(cols[-1])])
    return None


def dark_fold_trim(final, originals, ppm, cross):
    """Recognise a raised jacket fold by a moving reflection in overlapping scans."""
    h,w=final.shape[:2]
    reach=round(1.8*ppm)
    if ppm<10 or h<2.5*ppm or w<200*ppm or not .1*ppm<cross-w<2.5*ppm:
        return
    g=cv.cvtColor(final,cv.COLOR_BGR2GRAY)
    base=np.median(g[reach:],axis=0)
    if base.max()>48 or np.ptp(base)>22 or g[:reach].max()>186:
        return
    # A quiet, neutral margin beyond a nearly continuous specular ridge.
    if np.percentile(np.ptp(final,axis=2),99.9)>48:
        return
    smooth=cv.blur(g,(max(3,round(.4*ppm)),1)).astype(float)
    rise=smooth[:reach]-base
    peaks=rise.max(axis=0)
    if np.mean(peaks>12)<.94 or np.mean(peaks>65)<.22:
        return
    ends=np.max((rise>16)*np.arange(1,reach+1)[:,None],axis=0)
    if np.ptp(np.percentile(ends,[10,90]))<.36*ppm:
        return
    cut=int(np.percentile(ends,99.9))+1
    if cut>=reach or abs(cross-cut-w)>=cross-w or abs(cross-cut-w)>.65*ppm:
        return
    # Text, a second rule, and local detail beside the reflection veto the cut.
    if (smooth[cut:reach].max()>55 or np.any(np.ptp(final[:cut],axis=2)>65)):
        return
    # Local strokes perpendicular to a long specular line can disappear
    # in the blurred projection. Check both bright and dark ink at full resolution.
    kernel=np.ones((1,2*round(.43*ppm)+1),np.uint8)
    for op in (cv.MORPH_TOPHAT,cv.MORPH_BLACKHAT):
        response=cv.morphologyEx(g[:reach],op,kernel)
        components=cv.connectedComponentsWithStats(np.uint8(response>30))[2][1:]
        if np.any((components[:,cv.CC_STAT_HEIGHT]>.4*ppm) |
                  (components[:,cv.CC_STAT_AREA]>.08*ppm**2)):
            return
    detail=cv.absdiff(g,cv.medianBlur(g,5))>34
    n,_,stats,_=cv.connectedComponentsWithStats(detail.astype('uint8'))
    if n>1 and np.any((stats[1:,cv.CC_STAT_AREA]>.07*ppm**2) & (stats[1:,cv.CC_STAT_HEIGHT]>.11*ppm)):
        return
    if np.max(np.abs(np.diff(smooth[:cut],axis=1)))>18:return
    profiles=[]
    for name,band,valid,zero in originals:
        light=cv.cvtColor(band,cv.COLOR_BGR2GRAY)
        trusted=valid & (np.median(light[:zero//3],axis=0)>166)
        trusted &= np.abs(np.median(light[zero+reach:],axis=0)-base)<12
        if trusted.mean()<.12:continue
        # The line must actually move relative to the registered paper.
        profile=cv.blur(light[zero:zero+reach],(max(3,round(.5*ppm)),1)).astype(float)
        for donor,other,ok in profiles:
            shared=ok & trusted
            changed=shared & (np.max(abs(other-profile),axis=0)>38)
            if donor!=name and changed.sum()>4*ppm and np.mean(np.logical_or.reduce([trusted,ok]))>.96:
                return dict(method='straight shadow trim',pixels=cut,sources=[donor,name],
                            evidence='variable reflected fold on plain dark margin')
        profiles.append((name,profile,trusted))


def recover_jacket_overlaps(path, sources, dpi, face_evidence=None, *, repair=True, coverage=None, _faint=False):
    if len(sources) < 2 or not dpi or not np.isfinite(dpi):
        return []
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        return []
    height,width = image.shape[:2]
    ppm = dpi/25.4
    depth = round(2.7*ppm)+1
    sides = ['top','right','bottom','left']
    if min(width,height)<8*ppm or depth < 8:
        return []
    strips = [[] for _ in sides]
    gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    mask = np.ones(gray.shape,np.bool_)
    lengths = (width,height,width,height)
    mappings = edge_mappings(height,width)
    outside = round(2.6*ppm)
    columns = [np.arange(3,length-3,max(1,round(.16*ppm))) for length in lengths]
    accumulated = [None for _ in sides]
    offsets = None
    cv.setRNGSeed(1)
    if coverage is not None:
        coverage.update(read=0,registered=0)
    from scan_jacket_margin import backing, corner_trim, quiet_registration
    audit_only = coverage is not None and face_evidence is None and repair
    folds = [[] for _ in sides]
    tones, retry = [], []
    exterior = [[] for _ in sides]
    for path_in in sources:
        raw = cv.imread(str(path_in), cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        if coverage is not None: coverage["read"] += 1
        tone = backing(raw) if audit_only else None
        if tone is not None:
            tones.append(tone)
        registration = register_paper(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,mask,vinyl_tile=True, **({"faint_print":True} if _faint else {}))
        if registration is None:
            if tone is not None:
                retry.append((path_in,tone))
            continue
        inverse = np.linalg.inv(registration)
        if coverage is not None: coverage["registered"] += 1
        for turn, (mapping, length) in enumerate(zip(mappings,lengths)):
            if repair:
                strip = native_strip(raw,inverse@mapping,depth,length)
                if strip is not None:
                    strips[turn].append((Path(path_in).name,*strip))
            if audit_only and .1*ppm < lengths[(turn+1)%4]-length < 2.5*ppm:
                z=round(2.5*ppm)
                edge=native_strip(raw,inverse@mapping,depth,length,z)
                if edge is not None:
                    folds[turn].append((Path(path_in).name,*edge,z))
            if tone is not None:
                z=round(1.6*ppm)
                edge=native_strip(raw,inverse@mapping,depth,round(9*ppm),z)
                if edge is not None:
                    exterior[turn].append((*edge,z))
            if face_evidence is not None:
                strip = native_strip(raw,inverse@mapping,round(1.05*ppm),length,outside)
                if strip is not None:
                    candidates, offsets = face_profiles(*strip,outside,ppm,columns[turn])
                    previous = accumulated[turn]
                    accumulated[turn] = candidates if previous is None else np.maximum(previous,candidates)
    if audit_only and coverage["registered"] < 2 and coverage["read"] == len(sources):
        confirmed = set()
        for source,tone in retry:
            raw = cv.imread(str(source),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            if raw is None:
                continue
            side = quiet_registration(raw,gray,ppm,tone)
            if side is not None and side not in confirmed:
                confirmed.add(side)
                coverage["registered"] += 1
                coverage.setdefault("paper_transitions",[]).append(side)
            if coverage["registered"] >= 2:
                break
    if audit_only and not _faint and coverage["read"] == len(sources) and coverage["registered"] < 2:
        # No edits have been made. Retry the full audit, including the native
        # edge comparisons, using low-contrast print to align pale jackets.
        coverage.clear()
        coverage["faint_print_retry"] = True
        del image, gray, mask, raw
        return recover_jacket_overlaps(path, sources, dpi, coverage=coverage, _faint=True)
    if coverage is not None and (coverage["read"] < len(sources) or coverage["registered"] < 2):
        return []
    findings = []
    if repair:
        for turn,side in enumerate(sides):
            view = np.rot90(image,turn)[:depth]
            repaired,marks = repair_overlap(np.ascontiguousarray(view),strips[turn],ppm)
            if marks:
                view[:] = repaired
                findings.extend(dict(side=side,**mark) for mark in marks)
        # Do not change the geometry of a simultaneous face measurement.
        # Only a single unambiguous margin can be recut.
        if not findings and face_evidence is None and coverage is not None:
            proposals = []
            for turn, side in enumerate(sides):
                view = np.ascontiguousarray(np.rot90(image,turn)[:depth])
                mark = plain_trim(view, strips[turn], ppm)
                if not mark and folds[turn]:
                    mark = dark_fold_trim(view, folds[turn], ppm, lengths[(turn+1)%4])
                if mark:
                    proposals.append((turn, dict(side=side, **mark)))
            if len(proposals) == 1:
                turn, mark = proposals[0]
                image = np.rot90(np.rot90(image,turn)[mark['pixels']:],-turn)
                findings.append(mark)
    if audit_only and not findings:
        proposal = corner_trim(image,tones,ppm)
        if proposal is not None:
            image,mark = proposal
            findings.append(mark)
    mattes=[]
    if audit_only:
        from scan_jacket_margin import corner_mattes
        # A previously trimmed side moves two corners relative to its TIFF.
        # Only the opposite two still use the original registration.
        for item in findings:
            if item.get('method')=='straight shadow trim':
                turn=sides.index(item['side'])
                exterior[turn]=[]
                exterior[(turn+1)%4]=[]
        mattes=corner_mattes(image,tones,exterior,ppm)
    if findings or mattes:
        result=cv.cvtColor(image,cv.COLOR_BGR2BGRA)
        for turn,mask in mattes:
            n=len(mask)
            np.rot90(result,turn)[:n,:n,3]=mask
            findings.append(dict(method='registered backing at paper corner',
                                 corner=turn,pixels=int(np.count_nonzero(mask<255))))
        save(Path(path),result,opaque=True)
    if face_evidence is not None:
        for side,scores,x,length in zip(sides,accumulated,columns,lengths):
            if scores is not None:
                face_evidence[side]=physical_face(scores,offsets,x,length,ppm)
    return findings
