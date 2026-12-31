"""Recover a measured strip of the frontmost printed face of a cardboard sleeve."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from scan_loose_maxi_geometry import robust_line
from scan_paper_border import SIDES
from scan_paper_face import aligned_edge, measured_card_face, textured_shadow_boundary


@dataclass(frozen=True)
class PrintedEdge:
    line: np.ndarray
    stations: np.ndarray
    support: np.ndarray
    method: str


def transition_profiles(band, cut_row, ppm):
    """Score the arrival of print after a shadow, or after a pale paper transition."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    rough = np.linalg.norm(np.diff(band.astype(np.float32), n=2, axis=1), axis=2) / 3**.5
    px = lambda mm: max(1, round(mm*ppm))
    stations = np.arange(px(2.4), band.shape[1]-px(2.4), px(1.7))
    rows = np.arange(-px(.92), px(.24)+1) + cut_row
    def profile(values, start, stop, direction=1):
        samples = rows[:,None] + direction*np.arange(px(start), px(stop)+1)
        return np.median(values[samples], axis=1)

    scores = []
    for column in stations:
        region = slice(column-px(.72), column+px(.72))
        colour = np.median(lab[:,region], axis=1)
        texture = np.quantile(rough[:,region], .55, axis=1)
        before = profile(colour, .055, .20, -1)
        after = profile(colour, .08, .28)
        remote = profile(colour, .74, 1.10, -1)
        inner = np.median(colour[cut_row+px(.23):cut_row+px(.51)+1], axis=0)
        contrast = np.linalg.norm(after-before, axis=1)
        nearer = np.linalg.norm(before-inner, axis=1) - np.linalg.norm(after-inner, axis=1)
        outside = profile(texture, .07, .26, -1)
        inside = profile(texture, .09, .28)
        gain = np.maximum(0, inside-outside) * np.clip((inside-2)/4, 0, 1)
        printed = 2.6*np.minimum(gain,22) + np.minimum(contrast,45)*np.clip((gain-1)/4,0,1)
        shadow = (remote[:,0]-before[:,0] >= 16) & (np.linalg.norm(remote-before, axis=1) >= 16)
        pale_paper = shadow & (after[:,0]>=155) & (after[:,0]-before[:,0]>=12) & (nearer>=12)
        scores.append(printed + np.where(pale_paper, np.minimum(contrast,32), 0))
    return stations, rows-cut_row, np.asarray(scores)


def fit_print_track(stations, offsets, scores, width, ppm):
    """Find a single physical edge with readings distributed along its length."""
    intercepts = np.arange(-.92, .25, .045)*ppm
    slopes = np.linspace(-.75, .75, 43)*ppm
    scores = cv.GaussianBlur(scores,(0,1),sigmaX=max(.9,.065*ppm))
    regularized = 55*np.tanh(scores/55)
    best_score = -1.
    best = None
    position = stations/max(1,width-1)-.5
    for slope in slopes:
        candidates = intercepts[:,None] + slope*position
        distance = abs(candidates[:,:,None]-offsets)/ppm
        nearby = np.exp(-.5*(distance/.12)**2)
        response = np.maximum(0,(nearby*regularized).max(axis=2)-4).mean(axis=1)
        index = int(np.argmax(response))
        if response[index] > best_score:
            best_score,best = response[index],candidates[index]
    close = abs(best[:,None]-offsets) <= .20*ppm
    pick = np.where(close,scores,-1).argmax(axis=1)
    score = scores[np.arange(len(stations)),pick]
    samples = offsets[pick]
    valid = (score>=8) & close[np.arange(len(stations)),pick]
    if valid.sum()<12:
        return None
    fit = robust_line(stations[valid], samples[valid], ppm)
    supported = valid & (abs(samples-np.polyval(fit,stations))<=.19*ppm)
    return np.polyval(fit,np.arange(width)),supported


def additional_printed_edge(source, edge, turn, ppm):
    """Corroborate a straight paper line with print transitions at the same depth."""
    from scan_card_exposed_edge import direct_edge_profiles
    from scan_paper_face import loose_sheet_outline

    strip = aligned_edge(source,edge,turn,ppm)
    if strip is not None:
        band, outside, reference = strip
        stations,offsets,scores = transition_profiles(band,outside,ppm)
        paper = loose_sheet_outline(source,edge,turn,ppm)
        shadow = textured_shadow_boundary(band,ppm)
        candidates = []
        if paper is not None:
            candidates.append((paper-.10*ppm,'paper outline and print transition',.73))
        if shadow is not None:
            line = reference+np.polyval(shadow[0],np.arange(len(reference)))-outside
            candidates.append((line,'shadow and print transition',.63))
        for line,method,minimum in candidates:
            close = abs((line-reference)[stations,None]-offsets)<=.17*ppm
            backed = np.where(close,scores,0).max(axis=1)>=8
            if (backed.mean()>=minimum
                    and np.ptp(stations[backed])>=.80*len(reference)):
                return PrintedEdge(line,stations,backed,method)
    direct = direct_edge_profiles(source,edge,turn,ppm)
    if direct is not None:
        reference,stations,offsets,scores = direct
        if len(stations)>=20 and np.count_nonzero(scores.max(axis=1))>=.55*len(stations):
            track = fit_print_track(stations,offsets,scores,len(reference),ppm)
            if track is not None:
                line,support = track
                if (support.mean()>=.76 and np.ptp(stations[support])>=.80*len(reference)
                        and np.ptp(line)<=.32*ppm and
                        min(part.mean() for part in np.array_split(support,8))>=.25):
                    return PrintedEdge(reference+line,stations,support,'direct paper-to-backing contrast')
    return None


def printed_edge(source, edge, turn, ppm):
    strip = aligned_edge(source,edge,turn,ppm)
    if strip is None:
        return None
    band, outside, reference = strip
    stations,offsets,scores = transition_profiles(band,outside,ppm)
    if len(stations)<20:
        return None
    track = fit_print_track(stations,offsets,scores,len(reference),ppm)
    measured = measured_card_face(source,edge,turn,ppm)
    if measured is not None:
        line,positions,backed = measured
        # A separate line fit of the scanner edge and visible paper is the
        # preferred reading. It still needs witnesses of the print transition.
        close = abs((line-reference)[stations,None]-offsets) <= .24*ppm
        witnesses = (np.where(close,scores,0).max(axis=1)>=8)
        if witnesses.mean()>=.57 and np.ptp(stations[witnesses])>=.68*len(reference):
            return PrintedEdge(line,positions,backed,'paper face and print transition')
    if track is None:
        return None
    fitted, supported = track
    sectors = np.array_split(supported,8)
    distributed = min(section.mean() for section in sectors)>=.25
    central = (min(section.mean() for section in sectors[1:-1])>=.55
               and np.ptp(stations[supported])>=.72*len(reference)
               and np.ptp(fitted)<=.22*ppm)
    if supported.mean()>=.76 and (distributed or central):
        return PrintedEdge(reference+fitted,stations,supported,'print transition')

    shadow = textured_shadow_boundary(band,ppm)
    if shadow is None:
        return None
    physical = np.polyval(shadow[0],np.arange(len(reference)))-outside
    close = abs(physical[stations,None]-offsets) <= .20*ppm
    backed = np.where(close,scores,0).max(axis=1) >= 8
    if (backed.mean()<.45 or np.ptp(stations[backed])<.73*len(reference)
            or np.max(abs(fitted-physical))>.26*ppm):
        return None
    return PrintedEdge(reference+physical,stations,backed,'shadow and print transition')


def same_registration(before, after, shape, shift, ppm, *, tolerance_mm=.155):
    """Check that the newly registered output still describes the same scan coordinates."""
    h,w = shape[:2]
    points = np.float32([[.03*w,.03*h],[.97*w,.03*h],[.97*w,.97*h],[.03*w,.97*h],[w*.5,h*.5]])
    projected = cv.perspectiveTransform(points[None],after@np.linalg.inv(before))[0]
    return np.max(np.linalg.norm(projected-points-np.asarray(shift),axis=1)) <= tolerance_mm*ppm


def repair_support(edge, measured, losses, ppm):
    """Only add a strip where the source confirms missing print beside the output."""
    clearance = (.14 if measured.method=='print transition' else .115)*ppm
    if measured.method=='paper outline and print transition':
        # Keep a deeper margin where pale paper has a locally weak separation
        # from a pale scanning background.
        clearance = .21*ppm
    outline = measured.line+clearance
    sites = measured.stations
    shift = (edge.depth[sites]-outline[sites])/ppm
    minimum = .105
    broad = sum(loss['span_px'][1]-loss['span_px'][0] for loss in losses)>=.16*len(edge.depth)
    if (broad and measured.method=='print transition' and measured.support.mean()>=.80
            and np.median(shift)<minimum):
        # If both the loss and the recovered track extend along this side,
        # retain a small native-pixel margin at the measured transition.
        clearance = max(1.5,.075*ppm)
        outline = measured.line+clearance
        shift = (edge.depth[sites]-outline[sites])/ppm
        minimum = .065
    if not .14<=np.max(shift)<=.78 or np.median(shift)<minimum or np.min(shift)<-.20:
        return None
    missing = np.zeros(len(sites),bool)
    for loss in losses:
        start,stop = loss['span_px']
        missing |= (sites>=start-2.6*ppm)&(sites<=stop+2.6*ppm)
    proved = measured.support & (shift>=.9*minimum)
    # A shadow can produce an alert on a dark strip beside genuine lost
    # print. Require local evidence, except when the print loss is common
    # along the whole edge, as measured on both flanks of the alert.
    if np.count_nonzero(missing & proved)<2 and np.mean(proved)<.66:
        return None
    return outline


def confirmed_clearance(edges, source, turn, ppm, *, independent=False):
    """Measure the final cut in a fresh registration of the exported pixels."""
    finder = additional_printed_edge if independent else printed_edge
    reading = finder(source,edges[turn],turn,ppm)
    if reading is None:
        return None
    columns = reading.stations[reading.support]
    margin = (edges[turn].depth[columns]-reading.line[columns])/ppm
    if np.quantile(margin,.04)<-.075 or np.quantile(margin,.95)>.39:
        return None
    return reading


def trim_new_corner_backing(image, fixed, shift, edges, findings, turn, ppm):
    """Remove measured backing only from a new strip at an adjoining corner."""
    x,y = shift
    h,w = image.shape[:2]
    if x<0 or y<0 or x+w>fixed.shape[1] or y+h>fixed.shape[0]:
        return False
    old = np.zeros(fixed.shape[:2],dtype=np.uint8)
    old[y:y+h,x:x+w] = image[:,:,3]
    changed = False
    for item in findings:
        corner_turn = SIDES.index(item['side'])
        if item['kind']!='retained_backing' or (corner_turn-turn)%2!=1:
            continue
        edge = edges[corner_turn]
        start,stop = item['span_px']
        if (stop-start>.58*ppm or min(start,len(edge.depth)-1-stop)>1.1*ppm
                or item['depth_mm']>.40):
            continue
        inside = (edge.columns>=start-.12*ppm)&(edge.columns<=stop+.12*ppm)
        known = inside&edge.valid&edge.backing&(edge.offsets>0)
        if known.sum()<3:
            continue
        # Continue the measured corner limit to the end of the new strip.
        # Stopping at the first supported scan sample can leave a small hook
        # of backing attached beyond that sample.
        first_end = start<len(edge.depth)-1-stop
        columns = (np.arange(0,stop+1) if first_end
                   else np.arange(start,len(edge.depth)))
        measured = edge.columns[known]
        line = np.interp(columns,measured,edge.depth[measured]+edge.offsets[known])
        limit = np.uint8(np.rint(255*np.clip(np.arange(np.rot90(fixed,corner_turn).shape[0])[:,None]
                                             -line[None,:]+.5,0,1)))
        alpha = np.rot90(fixed[:,:,3],corner_turn)
        touched = slice(columns[0],columns[-1]+1)
        region = alpha[:,touched]
        original = np.rot90(old,corner_turn)[:,touched]
        reduced = np.maximum(np.minimum(region,limit),original)
        if np.any(reduced<region):
            region[:] = reduced
            changed = True
    return changed


def pale_edge_ambiguity(source, edge, turn, item, reading, ppm):
    """Recognize a small low-contrast paper margin inside two agreeing outline fits."""
    if reading.method!='paper outline and print transition':
        return False
    start,stop = item['span_px']
    if stop-start>1.3*ppm or min(start,len(edge.depth)-1-stop)<2*ppm:
        return False
    x = np.arange(start,stop+1)
    margin = (edge.depth[x]-reading.line[x])/ppm
    if np.min(margin)<.15 or np.max(margin)>.39:
        return False
    raw,covered,pad = source
    view,present = np.rot90(raw,turn),np.rot90(covered,turn)
    interior = np.arange(0,max(2,round(.13*ppm))+1)
    exterior = np.arange(-round(.83*ppm),-round(.59*ppm)+1)
    ys = edge.depth[x][None,:]+pad+np.r_[exterior,interior][:,None]
    if not present[ys,x[None,:]+pad].all():
        return False
    pixels = view[ys,x[None,:]+pad]
    colour = cv.cvtColor(pixels,cv.COLOR_BGR2LAB).astype(np.float32)
    a = np.median(colour[:len(exterior)],axis=(0,1))
    b = np.median(colour[len(exterior):],axis=(0,1))
    return min(a[0],b[0])>=225 and np.linalg.norm(a-b)<=23


def checked_extension(image, source, edges, frames, scans, ppm, turn, outline, measured, audit, excluded,
                      *, recovered_sides=(), independent=False):
    from scan_paper_border_review import assessment, extend_outline, observations
    extension = extend_outline(image,source,outline,turn,corner_ppm=ppm)
    if extension is None:
        return None
    fixed,shift = extension
    after_frames = []
    cv.setRNGSeed(1)
    checked_edges, registered = observations(fixed,scans,ppm,revision=True,registration=after_frames,border_mm=4.2)
    if (registered is None or not after_frames
            or not same_registration(frames[0],after_frames[0],image.shape,shift,ppm)):
        return None
    side = SIDES[turn]
    checked = assessment(checked_edges,ppm,excluded)
    if trim_new_corner_backing(image,fixed,shift,checked_edges,checked['findings'],turn,ppm):
        cv.setRNGSeed(1)
        after_frames.clear()
        checked_edges, registered = observations(fixed,scans,ppm,revision=True,registration=after_frames,border_mm=4.2)
        if (registered is None or not after_frames
                or not same_registration(frames[0],after_frames[0],image.shape,shift,ppm)):
            return None
        checked = assessment(checked_edges,ppm,excluded)
    opposite = (turn+2)%4
    x,y = shift
    h,w = image.shape[:2]
    old_area = fixed[y:y+h,x:x+w] if x>=0 and y>=0 else None
    rail = max(1,round(2.6*ppm))
    if old_area is not None and old_area.shape==image.shape and np.array_equal(
            np.rot90(old_area,opposite)[:rail],np.rot90(image,opposite)[:rail]):
        # New pixels on one side cannot change the measured opposite edge.
        # Preserve its audit when a second registration shifts optical samples.
        other_side = SIDES[opposite]
        for key in ('findings','unmeasured'):
            checked[key] = [item for item in checked[key] if item['side']!=other_side]
            checked[key].extend(item for item in audit[key] if item['side']==other_side)
    before_types = {(item['side'],item['kind']) for item in audit['findings'] if not item.get('within_tolerance')}
    serious = [item for item in checked['findings'] if not item.get('within_tolerance')]
    reading = confirmed_clearance(checked_edges,registered,turn,ppm,independent=independent)
    if reading is None and independent:
        reading = confirmed_clearance(checked_edges,registered,turn,ppm)
    if reading is None:
        return None
    pale = [item for item in serious if item['side']==side and item['kind']=='retained_backing'
            and pale_edge_ambiguity(registered,checked_edges[turn],turn,item,reading,ppm)]
    if any(item['kind']=='retained_backing' and (item['side'],item['kind']) not in before_types
           and item not in pale for item in serious):
        return None
    former_backing = [item for item in audit['findings']
                      if item['side']==side and item['kind']=='retained_backing']
    for item in serious:
        if item['side']!=side or item['kind']!='retained_backing' or item in pale:
            continue
        start,stop = item['span_px']
        if stop-start>.55*ppm or not any(
                start>=old['span_px'][0]-.20*ppm and stop<=old['span_px'][1]+.20*ppm
                for old in former_backing):
            return None
    if any(item['kind']=='rounded_notch' and (item['side'],item['kind']) not in before_types for item in serious):
        return None
    before = edges[turn].depth[measured.stations]
    improvement = np.maximum(0,before-outline[measured.stations])
    # The outer edge of the shadow may still register as a distant colour
    # boundary. The independent re-registration confirmed the printed face.
    confirmed_sides = {side}
    for previous in recovered_sides:
        earlier_turn = SIDES.index(previous)
        if (confirmed_clearance(checked_edges,registered,earlier_turn,ppm) is not None or
                confirmed_clearance(checked_edges,registered,earlier_turn,ppm,independent=True) is not None):
            confirmed_sides.add(previous)
    checked['findings'] = [item for item in checked['findings']
                           if item not in pale and
                           (item['side'] not in confirmed_sides or item['kind']!='missing_paper')]
    checked['unmeasured'] = [item for item in checked['unmeasured'] if item['side'] not in confirmed_sides]
    checked['unmeasured'].extend(dict(side=side,span_px=item['span_px'],coverage=0.) for item in pale)
    checked['status'] = ('conflict' if any(not item.get('within_tolerance') for item in checked['findings'])
                         else 'unmeasured' if checked['unmeasured'] else 'verified')
    repair = dict(side=side,kind='source_measured_printed_strip',basis=measured.method,
                  depth_mm=round(float(np.max(improvement))/ppm,3),
                  source_coverage=round(float(reading.support.mean()),3))
    return fixed,checked,repair


def corroborated_card_extension(image, source, edge, frame, scans, ppm, turn, losses, audit, excluded):
    """Keep more print where colour independently confirms a straight paper outline."""
    from scan_loose_maxi_geometry import paper_face_offsets
    from scan_paper_border_review import assessment, extend_outline, observations
    from scan_paper_face import loose_sheet_outline

    width = len(edge.depth)
    if sum(f['span_px'][1]-f['span_px'][0] for f in losses) < .24*width:
        return None
    physical = loose_sheet_outline(source,edge,turn,ppm)
    if physical is None:
        return None
    # Keep a generous clearance when the first contact can include a shadow.
    clearance = .42*ppm
    earlier = audit.get('printed_face_repair') or {}
    if earlier.get('kind')=='removed_shadow' and earlier['side']==SIDES[turn]:
        safe_reopening = earlier['pixels']-.07*ppm
        clearance = max(clearance,float(np.max(edge.depth-physical))-safe_reopening)
    outline = physical+clearance
    amount = (edge.depth-outline)/ppm
    if np.quantile(amount,.05)<.12 or np.max(amount)>.48:
        return None
    raw,covered,pad = source
    cut = np.pad(edge.depth.astype(float),pad,mode='edge')
    columns,offsets,valid,_,sharp = paper_face_offsets(raw,covered,turn,cut,pad,ppm)
    agrees = valid & sharp & (abs(edge.depth[columns]+offsets-physical[columns])<=.24*ppm)
    if agrees.mean()<.78 or min(section.mean() for section in np.array_split(agrees,8))<.48:
        return None
    candidate = extend_outline(image,source,outline,turn,corner_ppm=ppm)
    if candidate is None:
        return None
    fixed,shift = candidate
    frames = []
    cv.setRNGSeed(1)
    edges,rechecked = observations(fixed,scans,ppm,revision=True,registration=frames,border_mm=4.2)
    if rechecked is None or not frames or not same_registration(frame,frames[0],image.shape,shift,ppm):
        return None
    side = SIDES[turn]
    verified = assessment(edges,ppm,excluded)
    previous = {(f['side'],f['kind']) for f in audit['findings'] if not f.get('within_tolerance')}
    if any(f['side']==side or (f['side'],f['kind']) not in previous
           for f in verified['findings'] if not f.get('within_tolerance')):
        return None
    if {f['side'] for f in verified['unmeasured']} - {f['side'] for f in audit['unmeasured']} - {side}:
        return None
    repair = dict(side=side,kind='source_measured_printed_strip',
                  basis='paper outline corroborated by the source colour transition',
                  depth_mm=round(float(np.max(amount)),3),
                  source_coverage=round(float(agrees.mean()),3))
    return fixed,verified,repair


def shadow_bounded_outline(source, edge, turn, ppm, *, verify=False):
    """Keep the first retained pixels inside a measured coloured shadow."""
    from scan_paper_face import loose_sheet_outline

    physical = loose_sheet_outline(source,edge,turn,ppm)
    strip = aligned_edge(source,edge,turn,ppm)
    if physical is None or strip is None:
        return None
    band,zero,cut = strip
    px = lambda mm: max(1,round(mm*ppm))
    stations = np.arange(px(2.6),len(cut)-px(2.6),px(1.7))
    if len(stations)<20:
        return None
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profiles = np.stack([np.median(lab[:,x-px(.60):x+px(.60)],axis=1) for x in stations])
    physical_rows = np.rint(zero+physical[stations]-cut[stations]).astype(int)
    outside = physical_rows[:,None]-np.arange(px(.45),px(.90)+1)
    shaded = physical_rows[:,None]+np.arange(px(.10),px(.34)+1)
    if outside.min()<0 or shaded.max()>=zero:
        return None
    sample = np.arange(len(stations))[:,None]
    backing = np.median(profiles[sample,outside],axis=1)
    shadow = np.median(profiles[sample,shaded],axis=1)
    paper = np.median(profiles[:,zero+px(.10):zero+px(.34)+1],axis=1)
    lip = np.median(profiles[:,zero:zero+px(.10)],axis=1)
    chroma = backing[:,1:]-paper[:,1:]
    contrast = np.linalg.norm(chroma,axis=1)
    if (np.quantile(contrast,.05)<18 or np.mean(paper[:,0]>=145)<.32
            or np.mean(paper[:,0]<75)<.18):
        return None
    cast = np.sum((profiles[:,:,1:]-paper[:,None,1:])*chroma[:,None,:],axis=2)/np.maximum(1,contrast[:,None])
    shadow_cast = np.sum((shadow[:,1:]-paper[:,1:])*chroma,axis=1)/np.maximum(1,contrast)
    witnesses = (backing[:,0]-shadow[:,0]>=32)&(shadow_cast>=3.0)
    if witnesses.mean()<.78 or min(section.mean() for section in np.array_split(witnesses,8))<.45:
        return None
    # Chromatic evidence matters even on black ink. On a pale section the
    # scan must also have substantially recovered from the darkening.
    tolerance = np.clip(.15*(lip[:,0]-shadow[:,0]),12.,20.)
    clean = cast<=np.maximum(3.2,.135*contrast[:,None])
    clean &= (paper[:,None,0]<122)|(profiles[:,:,0]>=lip[:,None,0]-tolerance[:,None])
    offsets = np.arange(-px(.77),px(.10)+1)
    sustained = clean[:,zero+offsets[:,None]+np.arange(px(.24)+1)].all(axis=2)
    if not sustained.any(axis=1).all():
        return None
    limits = offsets[sustained.argmax(axis=1)]
    safe = max(float(np.quantile(limits,.95)),
               max(float(np.quantile(section,.85)) for section in np.array_split(limits,8)))
    if verify:
        # A crop already at the end of the cast should pass the same colour
        # measurement. A deeper inset still has to go through print recovery.
        if not -.26*ppm <= safe <= .085*ppm:
            return None
    elif not .11*ppm<=-safe<=.38*ppm:
        return None
    return cut+safe,float(witnesses.mean())


def recover_shadow_bounded_strip(image, source, edge, frame, scans, ppm, turn, losses, audit, excluded):
    """Recover a conservative strip when the outer reading also includes a shadow."""
    from scan_paper_border_review import assessment, extend_outline, observations

    if sum(f['span_px'][1]-f['span_px'][0] for f in losses)<.24*len(edge.depth):
        return None
    measured = shadow_bounded_outline(source,edge,turn,ppm)
    if measured is None:
        return None
    outline,coverage = measured
    candidate = extend_outline(image,source,outline,turn,corner_ppm=ppm)
    if candidate is None:
        return None
    fixed,shift = candidate
    frames = []
    cv.setRNGSeed(1)
    edges,rechecked = observations(fixed,scans,ppm,revision=True,registration=frames,border_mm=4.2)
    if (rechecked is None or not frames
            or not same_registration(frame,frames[0],image.shape,shift,ppm,tolerance_mm=.075)):
        return None
    side = SIDES[turn]
    verified = assessment(edges,ppm,excluded)
    previous = {(f['side'],f['kind']) for f in audit['findings'] if not f.get('within_tolerance')}
    if any((f['side'],f['kind']) not in previous or (f['side']==side and f['kind']!='missing_paper')
           for f in verified['findings'] if not f.get('within_tolerance')):
        return None
    if {f['side'] for f in verified['unmeasured']} - {f['side'] for f in audit['unmeasured']} - {side}:
        return None
    repair = dict(side=side,kind='source_measured_printed_strip',
                  basis='paper and colour measured inside scanner shadow',
                  depth_mm=round(float(np.median(edge.depth-outline))/ppm,3),
                  source_coverage=round(coverage,3))
    return fixed,verified,repair


def recover_printed_card_edges(image, scans, ppm, audit, excluded, trimmed_edge, *, card_back=False):
    """Recover actual print at a straight side while leaving a measured fold as it is."""
    from scan_paper_border_review import observations
    from scan_paper_face_confirmation import confirmed_fold_section
    repairs = []
    skipped = set(excluded)
    if trimmed_edge:
        skipped.add(trimmed_edge.get('side'))
    earlier = audit.get('printed_face_repair') or {}
    with_loss = {item['side'] for item in audit['findings'] if item['kind']=='missing_paper'}
    # Secure the confirmed loss before extending an uncertain neighbouring
    # side. Adding the neighbour first shifts the available corner samples.
    for turn in sorted(range(len(SIDES)),key=lambda index: SIDES[index] not in with_loss):
        side = SIDES[turn]
        losses = [item for item in audit['findings'] if item['side']==side and item['kind']=='missing_paper']
        uncertain = [item for item in audit['unmeasured'] if item['side']==side]
        if side in skipped or (not losses and not uncertain):
            continue
        cv.setRNGSeed(1)
        frames = []
        edges,source = observations(image,scans,ppm,revision=True,registration=frames,border_mm=4.2)
        if source is None or not frames:
            break
        edge = edges[turn]
        if card_back and not losses:
            corner = round(2.2*ppm)
            if any(confirmed_fold_section(source,edge,turn,ppm,max(start,corner),
                                          min(stop,len(edge.depth)-corner)) is not None
                   for start,stop in (item['span_px'] for item in uncertain)):
                # The cut already follows the printed panel. The exterior
                # reading can be its exposed underlying layer.
                continue
        for independent,finder in ((False,printed_edge),(True,additional_printed_edge)):
            measured = finder(source,edge,turn,ppm)
            if measured is None:
                continue
            keep = measured.stations[measured.support]
            margin = (edge.depth[keep]-measured.line[keep])/ppm
            if not losses and (np.median(margin)<.29 or np.quantile(margin,.08)<.19):
                continue
            if card_back and not losses:
                # The back can expose an underlying flap. A shadow-only fit
                # does not justify extending it. Require the measured face
                # and print transition along the same side.
                if (measured.method!='paper face and print transition'
                        or np.quantile(margin,.08)<.34):
                    continue
            outline = repair_support(edge,measured,losses or uncertain,ppm)
            if outline is None:
                continue
            if earlier.get('kind')=='removed_shadow' and earlier['side']==side:
                # Reopen only part of a prior shadow trim, after measuring the
                # printed face independently. The rest of the shadow stays out.
                amount = np.max(edge.depth[measured.stations]-outline[measured.stations])
                if amount > earlier['pixels']-.12*ppm:
                    continue
            verified = checked_extension(image,source,edges,frames,scans,ppm,turn,outline,measured,audit,excluded,
                                         recovered_sides=[repair['side'] for repair in repairs],
                                         independent=independent)
            if verified is not None:
                image,rechecked,repair = verified
                audit = dict(audit, **rechecked)
                repairs.append(repair)
                break
        else:
            if losses:
                recover = corroborated_card_extension if card_back else recover_shadow_bounded_strip
                verified = recover(image,source,edge,frames[0],scans,ppm,turn,losses,audit,excluded)
                if verified is not None:
                    image,rechecked,repair = verified
                    audit = dict(audit, **rechecked)
                    repairs.append(repair)
    return image,audit,repairs


def backed_face(source, edge, turn, ppm):
    """Measure a straight face using both glass/paper geometry and print texture."""
    measured = measured_card_face(source,edge,turn,ppm)
    strip = aligned_edge(source,edge,turn,ppm,max_drift_mm=.68)
    if measured is None or strip is None:
        return None
    line,_,_ = measured
    band, outside, cut = strip
    stations, offsets, scores = transition_profiles(band,outside,ppm)
    matches = abs((line-cut)[stations,None]-offsets) <= .235*ppm
    support = np.where(matches,scores,0).max(axis=1)>=8
    if support.mean()<.80 or min(part.mean() for part in np.array_split(support,8))<.48:
        return None
    return line, stations, support, band, outside, cut


def repair_verified_back_margin(path, scans, dpi, audit, *, excluded=()):
    """Restore a close-cut printed face or remove its measured unprinted outer rim."""
    from pathlib import Path
    from scan_card_shadow_edge import ink_at_cut
    from scan_paper_border_review import assessment, extend_outline, observations, save

    pending = {item['side'] for item in audit.get('unmeasured',())}-set(excluded)
    ppm = float(dpi or 0.)/25.4
    if not pending or len(scans)!=1 or not 10<=ppm<=78:
        return audit
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8
            or image.shape[0]*image.shape[1]>35_000_000):
        return audit
    cv.setRNGSeed(1)
    frames=[]
    edges, source = observations(image,scans,ppm,revision=True,registration=frames,border_mm=4.2)
    if source is None or not frames:
        return audit
    for turn,side in enumerate(SIDES):
        if side not in pending:
            continue
        edge=edges[turn]
        measured=backed_face(source,edge,turn,ppm)
        if measured is None:
            continue
        line, _, _, band, outside, cut=measured
        guard=round(2.8*ppm)
        body=slice(guard,-guard)
        difference=(line-edge.depth)[body]/ppm
        if np.ptp(difference)>.12:
            continue
        if -.57<=difference.min() and difference.max()<=-.42:
            proposal=line+.14*ppm
            extension=extend_outline(image,source,proposal,turn,corner_ppm=ppm)
            if extension is None:
                continue
            fixed,origin=extension
            change='restored_verified_card_face'
        elif .30<=difference.min() and difference.max()<=.58:
            proposal=line-.14*ppm
            preserve = np.arange(len(line))
            if ink_at_cut(band,outside+proposal-cut,(preserve>=guard)&(preserve<len(line)-guard),ppm):
                continue
            fixed=image.copy()
            alpha=np.rot90(fixed[:,:,3],turn)
            limit=np.uint8(np.rint(255*np.clip(np.arange(len(alpha))[:,None]-proposal+.5,0,1)))
            np.minimum(alpha,limit,out=alpha)
            origin=(0,0)
            change='trimmed_verified_card_rim'
        else:
            continue
        cv.setRNGSeed(1)
        checked_frames=[]
        checked, aligned=observations(fixed,scans,ppm,revision=True,registration=checked_frames,border_mm=4.2)
        if aligned is None or not checked_frames or not same_registration(frames[0],checked_frames[0],image.shape,origin,ppm):
            continue
        audit_after=assessment(checked,ppm,excluded)
        prior_types={(item['side'],item['kind']) for item in audit.get('findings', ())}
        if any(f['side']!=side and (f['side'],f['kind']) not in prior_types
               and not f.get('within_tolerance') for f in audit_after['findings']):
            continue
        rechecked=backed_face(aligned,checked[turn],turn,ppm)
        if rechecked is None:
            continue
        verified, stations, supported, *_=rechecked
        distance=(checked[turn].depth-verified)[body]/ppm
        if distance.min()<-.21 or distance.max()>.25 or np.ptp(distance)>.14:
            continue
        side_findings=[item for item in audit_after['findings'] if item['side']==side]
        if any(item['kind']!='missing_paper' for item in side_findings):
            continue
        # A broad colour detector may report the edge of an underlying
        # layer. Only replace that measurement where the local print agrees
        # with the independently registered paper face through the span.
        for item in [*side_findings,*(s for s in audit_after['unmeasured'] if s['side']==side)]:
            start,stop=item['span_px']
            near=(stations>=start-2*ppm)&(stations<=stop+2*ppm)
            if near.sum()<4 or supported[near].mean()<.70:
                break
        else:
            save(Path(path),fixed,False)
            findings=[item for item in audit['findings'] if item['side']!=side]
            unresolved=[item for item in audit['unmeasured'] if item['side']!=side]
            status=('conflict' if any(not f.get('within_tolerance') for f in findings) else
                    'unmeasured' if unresolved else 'verified')
            evidence=dict(side=side,basis='paper face and print confirmed after correction',
                          span_px=[guard,len(verified)-guard-1],coverage=round(float(supported.mean()),3))
            repair=dict(side=side,kind=change,depth_mm=round(float(np.max(abs((proposal-edge.depth)[body])))/ppm,3))
            return dict(audit,status=status,findings=findings,unmeasured=unresolved,
                        confirmed_sections=[*audit.get('confirmed_sections',()),evidence],
                        repaired=[*audit.get('repaired',()),repair],
                        side_lengths=audit_after['side_lengths'],
                        size_mm=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]])
    return audit


def trim_layered_card_lip(path, scans, dpi, audit, *, excluded=()):
    """Trim a folded lip when two source readings place the same printed boundary."""
    from pathlib import Path
    from scan_card_shadow_edge import ink_at_cut
    from scan_paper_border_review import assessment, observations, save

    pending = {item['side'] for item in audit.get('unmeasured',())}-set(excluded)
    if not pending.intersection(('top','bottom')) or len(scans)!=1 or not dpi:
        return audit
    ppm=dpi/25.4
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8
            or not 10<=ppm<=78 or image.shape[0]*image.shape[1]>35_000_000):
        return audit
    frames=[]
    cv.setRNGSeed(1)
    edges,source=observations(image,scans,ppm,revision=True,registration=frames,border_mm=4.2)
    if source is None or not frames:
        return audit
    for turn in (0,2):
        side=SIDES[turn]
        if side not in pending or any(item['side']==side for item in audit.get('findings',())):
            continue
        edge=edges[turn]
        aligned=aligned_edge(source,edge,turn,ppm,max_drift_mm=.75)
        if aligned is None:
            continue
        band,outside,cut=aligned
        tracks=[]
        columns=np.arange(len(cut))
        central=(columns>=2.8*ppm)&(columns<len(cut)-2.8*ppm)
        for depth in (.2,.5):
            shift=round(depth*ppm)
            stations,offsets,scores=transition_profiles(band,outside+shift,ppm)
            fit=fit_print_track(stations,offsets,scores,len(cut),ppm)
            if fit is None:
                break
            line,support=fit
            witnessed=stations[support]
            if (support.mean()<.80 or witnessed[0]>4.2*ppm or len(cut)-witnessed[-1]>4.2*ppm
                    or np.max(np.diff(witnessed))>9*ppm
                    or min(s.mean() for s in np.array_split(support,8))<.42):
                break
            tracks.append((line+shift,float(support.mean())))
        if len(tracks)!=2 or np.max(abs(tracks[0][0]-tracks[1][0]))>.095*ppm:
            continue
        face=cut+np.minimum(tracks[0][0],tracks[1][0])
        proposal=face-.07*ppm
        delta=proposal-edge.depth
        touched=central&(delta>.45)
        if (touched.mean()<.30 or np.max(delta[central])>.62*ppm
                or np.min(delta[central])<-.20*ppm
                or ink_at_cut(band,outside+proposal-cut,touched,ppm)):
            continue
        fixed=image.copy()
        alpha=np.rot90(fixed[:,:,3],turn)
        limit=np.uint8(np.rint(255*np.clip(np.arange(len(alpha))[:,None]-proposal+.5,0,1)))
        np.minimum(alpha,limit,out=alpha)
        after_frames=[]
        cv.setRNGSeed(1)
        checked,_=observations(fixed,scans,ppm,registration=after_frames,revision=True,border_mm=4.2)
        if checked is None or not after_frames or not same_registration(frames[0],after_frames[0],image.shape,(0,0),ppm):
            continue
        after=assessment(checked,ppm,excluded)
        prior_types={(item['side'],item['kind']) for item in audit.get('findings', ())}
        if any((f['side']==side or (f['side'],f['kind']) not in prior_types)
               and not f.get('within_tolerance') for f in after['findings']):
            continue
        gap=(checked[turn].depth-face)[central]/ppm
        if gap.min()<-.135 or gap.max()>.17:
            continue
        save(Path(path),fixed,False)
        findings=audit.get('findings',[])
        unresolved=[item for item in audit.get('unmeasured',()) if item['side']!=side]
        status=('conflict' if any(not f.get('within_tolerance') for f in findings) else
                'unmeasured' if unresolved else 'verified')
        evidence=dict(side=side,basis='fold confirmed by two source print profiles',
                      span_px=[round(2.8*ppm),len(face)-round(2.8*ppm)-1],
                      coverage=round(min(track[1] for track in tracks),3))
        repair=dict(side=side,kind='trimmed_measured_fold',
                    depth_mm=round(float(np.max(delta[central]))/ppm,3))
        return dict(audit,status=status,unmeasured=unresolved,
                    confirmed_sections=[*audit.get('confirmed_sections',()),evidence],
                    repaired=[*audit.get('repaired',()),repair],
                    size_mm=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]])
    return audit
