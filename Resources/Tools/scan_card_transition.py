"""Straight boundaries on coloured backing when one side contains two kinds of print."""
import cv2 as cv
import numpy as np


def stations(band, zero, ppm):
    half = round(1.05*ppm)
    centres = np.arange(2*half,band.shape[1]-2*half,half)
    gray = cv.cvtColor(band,cv.COLOR_BGR2GRAY)
    return centres, np.array([np.median(gray[:,x-half:x+half],axis=1) for x in centres])


def reversed_fold(band, zero, ppm):
    """Locate a fold where dark ink ends on one panel and starts on the other."""
    cols, g = stations(band,zero,ppm)
    width = band.shape[1]
    rows = np.arange(zero-round(.16*ppm),zero+round(1.12*ppm))
    contrast = g[:,rows+1]-g[:,rows-1]
    i = np.arange(len(cols))
    pick = abs(contrast).argmax(1)
    jump = contrast[i,pick]
    pos = rows[pick]
    # At light-to-dark steps the outer strip must be white. A separate
    # dark-to-light section must enter white paper on the very same line.
    distance = round(.19*ppm)
    rising = (jump>=22) & (g[i,pos+distance]>225)
    falling = (jump<=-22) & (g[i,pos-distance]>225)
    use = rising | falling
    if use.mean()<.68 or min(rising.mean(),falling.mean())<.2:
        return None
    fit = np.polyfit(cols[use],pos[use],1)
    support = use & (abs(np.polyval(fit,cols)-pos) < .10*ppm)
    if (support.mean()<.68 or min(s.mean() for s in np.array_split(support,6))<.24 or
            min((rising&support).mean(),(falling&support).mean())<.2):
        return None
    line = np.polyval(np.polyfit(cols[support],pos[support],1),np.arange(width))
    if np.ptp(line)>.25*ppm:
        return None
    # A printed stripe inside the design is not a physical lip. Verify the
    # strip ends against coloured backing within a millimetre on both sides.
    outside = np.median(band[:round(.25*ppm)],axis=(0,1)).astype(float)
    direction = outside-outside.mean()
    if np.ptp(outside)<28:
        return None
    score = band.astype('float32') @ direction/(direction @ direction)
    at = np.rint(line[cols]).astype(int)
    outer = score[at-round(1.04*ppm),cols]
    inner = score[at+distance,cols]
    if (outer>.45).mean()<.86 or (inner<.42).mean()<.78:
        return None
    return line+.5, float(support.mean())


def mixed_shadow(band,zero,ppm):
    """Measure a dark scanner shadow ending on a partly light, partly dark face."""
    cols,g = stations(band,zero,ppm)
    width = band.shape[1]
    outside = np.median(band[:round(.2*ppm)],axis=0).astype(float)
    if np.mean(np.ptp(outside,axis=1)>18)<.9:
        return None
    shade = g[:,zero-round(.85*ppm):zero-round(.12*ppm)].min(1)
    inside = np.median(g[:,zero+round(.48*ppm):zero+round(.8*ppm)],axis=1)
    if np.mean((shade<50)&(g[:,0]>110))<.9 or np.mean(inside<55)<.25:
        return None
    rows = np.arange(zero-round(.35*ppm),zero+round(.48*ppm))
    reached = (g[:,rows] >= (shade+.86*(inside-shade))[:,None])
    hard = np.lib.stride_tricks.sliding_window_view(reached,3,axis=1).all(2)
    clear = (inside>135)&hard.any(1)
    pos = rows[hard.argmax(1)]
    if clear.mean()<.3 or np.ptp(cols[clear])<.52*width:
        return None
    med = np.median(pos[clear])
    support = clear & (abs(pos-med)<.20*ppm)
    if support.mean()<.3 or np.ptp(cols[support])<.50*width:
        return None
    # Keep one straight cut through both the lettering and pale paper.
    line = np.polyval(np.polyfit(cols[support],pos[support],1),np.arange(width))
    if np.ptp(line)>.20*ppm or abs(line-zero).max()>.42*ppm:
        return None
    samples = np.rint(line[cols]).astype(int)
    val = g[np.arange(len(cols)),samples]
    if np.quantile((val-shade)[support]/(inside-shade)[support],.1)<.70:
        return None
    return line, float(support.mean())


def transition_line(data, turn, ppm, back):
    raw,covered,pad = data
    strip = np.s_[pad-round(1.9*ppm):pad+round(2*ppm),pad:-pad]
    if not np.rot90(covered,turn)[strip].all():
        return None
    fn = reversed_fold if back else mixed_shadow
    result = fn(np.rot90(raw,turn)[strip],round(1.9*ppm),ppm)
    if result is None:
        return None
    return result[0]-round(1.9*ppm),result[1]


def resolve_transition(report, side, evidence):
    """Only the measured straight section can supersede an ambiguous profile."""
    start, stop = evidence['span_px']
    def unresolved(item):
        a,b = item['span_px']
        return (item['side'] != side or item.get('kind','missing_paper') != 'missing_paper'
                or a < start or b > stop)
    findings = [i for i in report['findings'] if unresolved(i)]
    pending = [i for i in report['unmeasured'] if unresolved(i)]
    status = ('conflict' if any(not i.get('within_tolerance') for i in findings) else
              'unmeasured' if pending or report.get('reason') else 'verified')
    return dict(report, status=status, findings=findings, unmeasured=pending,
                confirmed_sections=[*report.get('confirmed_sections',()),evidence])


def confirm_transition(path, scans, dpi, report, repair, back):
    """Measure again from the saved PNG, never trust an earlier fitted line."""
    from scan_paper_border_review import observations, SIDES
    if len(scans)!=1 or not dpi or not 12<=dpi/25.4<=60 or report.get('reason'):
        return report
    side = repair['side']
    turn = SIDES.index(side)
    if back != (turn%2 == 0):
        return report
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8:
        return report
    ppm = dpi/25.4
    cv.setRNGSeed(1)
    edges, source = observations(image,scans,ppm,revision=True)
    if source is None:
        return report
    fit = transition_line(source,turn,ppm,back)
    if fit is None:
        return report
    line,support = fit
    depth = edges[turn].depth
    matches = np.abs(depth-line) <= .09*ppm
    if not matches[round(ppm):-round(ppm)].all():
        return report
    # Include endpoints only while the measured outline agrees there too.
    start,stop = supported_span(matches)
    return resolve_transition(report,side,dict(side=side,basis=repair['kind'],
                              span_px=[start,stop],coverage=round(support,3)))


def supported_span(matches):
    mid = len(matches)//2
    before = np.flatnonzero(~matches[:mid])
    after = np.flatnonzero(~matches[mid:])
    return [int(before[-1]+1) if before.size else 0,
            int(mid+after[0]-1) if after.size else len(matches)-1]


def finish_card(path, scans, dpi, audit, excluded, *, back):
    from pathlib import Path
    from scan_paper_border_review import observations, extend_outline, assessment, save, SIDES
    from scan_card_print_recovery import same_registration
    if len(scans)!=1 or not dpi or not 12<=dpi/25.4<=60 or audit.get('reason'):
        return audit
    pending = [*audit.get('findings',()), *audit.get('unmeasured',())]
    if not pending or len({p['side'] for p in pending})!=1:
        return audit
    side = pending[0]['side']
    if side in excluded or any(p.get('kind','missing_paper')!='missing_paper' for p in pending):
        return audit
    turn = SIDES.index(side)
    if back and (turn%2 or audit.get('findings')):
        return audit
    if not back and (not turn%2 or not audit.get('findings')):
        return audit
    ppm = dpi/25.4
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8
            or not all(112<=n/ppm<=132 for n in image.shape[:2])):
        return audit
    frames = []
    cv.setRNGSeed(1)
    edges, source = observations(image,scans,ppm,revision=True,registration=frames)
    if source is None or not frames:
        return audit
    raw,covered,pad = source
    depth = edges[turn].depth
    central = slice(round(ppm),-round(ppm))
    result = transition_line(source,turn,ppm,back)
    if result is None:
        return audit
    line,support = result
    delta = (line-depth)[central]/ppm
    if (delta.max() > (.75 if back else .23) or delta.min() < (0 if back else -.24)
            or (delta>.08).mean() < .32 or np.max(abs(np.diff(depth[central].astype(float))))>1):
        return audit
    if back:
        fixed = image.copy()
    else:
        reveal = extend_outline(image,source,line,turn,corner_ppm=ppm,preserve_frame=True)
        if reveal is None or reveal[1]!=(0,0) or reveal[0].shape!=image.shape:
            return audit
        fixed = reveal[0]
    alpha = np.rot90(fixed[:,:,3],turn)
    n = round(1.5*ppm)
    limit = np.uint8(np.rint(255*np.clip(np.arange(n)[:,None]-line+.5,0,1)))
    np.minimum(alpha[:n],limit,out=alpha[:n])
    after = []
    cv.setRNGSeed(1)
    checked, again = observations(fixed,scans,ppm,revision=True,registration=after)
    if (again is None or not after or not same_registration(frames[0],after[0],image.shape,(0,0),ppm)):
        return audit
    second = transition_line(again,turn,ppm,back)
    if second is None or np.max(abs(checked[turn].depth[central]-second[0][central]))>.09*ppm:
        return audit
    review = assessment(checked,ppm,excluded)
    if any(f['kind']=='retained_backing' and not f.get('within_tolerance') for f in review['findings']):
        return audit
    basis = 'opposite print transitions at a fold' if back else 'mixed print and shadow transition'
    repair = dict(side=side,kind=basis,range_mm=[round(float(t),3) for t in (delta.min(),delta.max())])
    span = supported_span(abs(checked[turn].depth-second[0])<=.09*ppm)
    evidence = dict(side=side,basis=basis,span_px=span,coverage=round(min(support,second[1]),3))
    review = resolve_transition(review, side, evidence)
    if review['status']=='conflict':
        return audit
    save(Path(path),fixed,False)
    return dict(review, size_mm=[round(n/ppm,1) for n in fixed.shape[1::-1]],
                repaired=[*audit.get('repaired',()),repair])
