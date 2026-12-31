"""Use the printed paper surface to protect low text on a straight card edge."""

import cv2 as cv
import numpy as np

from scan_loose_maxi_geometry import robust_line
from scan_paper_face import aligned_edge


def printed_bottom_line(band, zero, ppm):
    """Measure one line from the texture and colour of the paper next to the shadow."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    texture = np.linalg.norm(np.diff(lab,n=2,axis=1),axis=2)/3**.5
    px = lambda mm: max(1,round(mm*ppm))
    width = band.shape[1]
    stations = np.arange(px(2.2),width-px(2.2),px(1.45))
    if len(stations)<20:
        return None
    rows = np.arange(-px(.64),px(.40)+1)
    sustained = zero+rows[:,None]+np.arange(px(.10)+1)
    raster = []
    colour = []
    for column in stations:
        area = slice(column-px(.72),column+px(.72))
        outside = slice(zero-px(.98),zero-px(.76))
        inside = slice(zero+px(.34),zero+px(.50))
        backing = np.median(lab[outside,area,1:],axis=(0,1))
        paper = np.median(lab[inside,area,1:],axis=(0,1))
        direction = paper-backing
        energy = np.sum(direction**2)
        if energy<11**2:
            raster.append(np.nan)
            colour.append(np.nan)
            continue
        quiet = np.quantile(texture[outside,area],.65)
        printed = np.quantile(texture[zero+px(.26):zero+px(.43),area],.65)
        variation = np.quantile(texture[:,area],.65,axis=1)
        chroma = ((np.median(lab[:,area,1:],axis=1)-backing)@direction)/energy
        ink = (variation[sustained]>=max(3.6,2.4*quiet,.28*printed)).all(axis=1)
        on_paper = (chroma[sustained]>=.48).all(axis=1)
        raster.append(rows[ink.argmax()] if ink.any() else np.nan)
        colour.append(rows[on_paper.argmax()] if on_paper.any() else np.nan)
    fits = []
    for observations,tolerance in ((raster,.17),(colour,.10)):
        readings = np.asarray(observations)
        valid = np.isfinite(readings)
        if valid.mean()<.86 or min(part.mean() for part in np.array_split(valid,8))<.64:
            return None
        fit = robust_line(stations[valid],readings[valid],ppm)
        if np.quantile(abs(readings[valid]-np.polyval(fit,stations[valid])),.90)>tolerance*ppm:
            return None
        fits.append(np.polyval(fit,[0,width-1]))
    if np.max(abs(fits[0]-fits[1]))>.19*ppm:
        return None
    # Bound the movement at both ends while retaining one straight line.
    endpoints = np.clip(np.maximum(*fits)+.065*ppm,-.16*ppm,.18*ppm)
    adjustment = np.linspace(*endpoints,width)
    evidence = np.maximum(raster,colour)
    extending = (adjustment[stations]<-.05*ppm)&np.isfinite(evidence)
    if extending.sum()<12 or np.quantile((adjustment[stations]-evidence)[extending],.10)<-.065*ppm:
        return None
    return adjustment


def measure_printed_letters(band, zero, adjustment, spans, ppm):
    """Check that the closest real strokes gain room without clipping others."""
    px = lambda mm: max(1,round(mm*ppm))
    top = zero-px(.25)
    grey = cv.cvtColor(band[top:zero+px(1.82)],cv.COLOR_BGR2GRAY)
    grey = cv.GaussianBlur(grey,(0,0),max(.8,.053*ppm))
    light = cv.morphologyEx(grey,cv.MORPH_CLOSE,np.ones((1,px(1.7)|1),np.uint8))
    strokes = np.uint8(light.astype(np.int16)-grey>=27)
    _,labels,stats,_ = cv.connectedComponentsWithStats(strokes)
    start = stats[:,cv.CC_STAT_TOP]
    width,height,area = stats[:,cv.CC_STAT_WIDTH:].T
    letters = ((width>=px(.13)) & (width<=px(2.25)) & (height>=px(.29))
               & (height<=px(1.78)) & (area>=max(12,round(.034*ppm**2)))
               & (start>=2) & (start<=px(1.56)))
    letters[0] = False
    y,x = np.nonzero(letters[labels])
    in_text = np.zeros(len(x),bool)
    for left,right in spans:
        in_text |= (x>=left)&(x<=right)
    if np.count_nonzero(in_text)<40:
        return None
    before = y+top-zero
    after = before-adjustment[x]
    old_gap,new_gap = float(before[in_text].min()/ppm),float(after[in_text].min()/ppm)
    if old_gap>.10 or new_gap<.105 or new_gap-old_gap<.065 or after.min()<.075*ppm:
        return None
    return old_gap,new_gap,(band.shape[1]-1-x,after)


def recover_bottom_text(image, edges, source, frame, scans, findings, ppm, excluded):
    """Recover margin beneath a verified text line on a cardboard back."""
    from scan_paper_border_review import assessment, extend_outline, observations
    from scan_card_print_recovery import same_registration

    marks = [m for m in findings if m['side']=='bottom' and 'source_glyph_gap_mm' in m]
    if not marks or min(m['gap_mm'] for m in marks)>.10:
        return None
    turn = 2
    edge = edges[turn]
    registered = aligned_edge(source,edge,turn,ppm,max_drift_mm=.68)
    if registered is None:
        return None
    band,zero,cut = registered
    adjustment = printed_bottom_line(band,zero,ppm)
    if adjustment is None:
        return None
    end = len(cut)-1
    spans = [(end-right,end-left) for left,right in (mark['span_px'] for mark in marks)]
    clearance = measure_printed_letters(band,zero,adjustment,spans,ppm)
    if clearance is None:
        return None
    outline = cut+adjustment
    result = extend_outline(image,source,outline,turn,corner_ppm=ppm,preserve_frame=True)
    if result is None:
        return None
    fixed,origin = result
    if origin!=(0,0) or fixed.shape[1]!=image.shape[1]:
        return None
    new_bottom = np.rot90(fixed[:,:,3],turn)
    rows = np.arange(len(new_bottom))[:,None]-(fixed.shape[0]-image.shape[0])
    limit = np.uint8(np.rint(255*np.clip(rows-outline+.5,0,1)))
    np.minimum(new_bottom,limit,out=new_bottom)
    # A corner can have its first opaque pixel far from the bottom. Keep
    # the original left and right edges above the band measured here.
    band_top = max(0,image.shape[0]-1-int(np.ceil(np.maximum(cut,outline).max()+1)))
    fixed[:band_top] = image[:band_top]
    old_gap, _, (ink_columns, ink_depth) = clearance
    columns = end - ink_columns
    ink_rows = np.rint(ink_depth + outline[columns]).astype(int) + fixed.shape[0] - image.shape[0]
    visible = new_bottom >= 128
    if np.any((ink_rows < 0) | (ink_rows >= len(visible))) or not visible[ink_rows, columns].all():
        return None
    retained = ink_rows - visible.argmax(axis=0)[columns]
    near_text = np.zeros(len(columns), dtype=bool)
    for left, right in spans:
        near_text |= (columns >= left) & (columns <= right)
    new_gap = float(retained[near_text].min() / ppm)
    if new_gap < .10 or new_gap - old_gap < .065:
        return None
    before = assessment(edges,ppm,excluded)
    frames = []
    cv.setRNGSeed(1)
    checked,_ = observations(fixed,scans,ppm,revision=True,registration=frames)
    if checked is None or not frames or not same_registration(frame,frames[0],image.shape,origin,ppm,tolerance_mm=.10):
        return None
    verified = assessment(checked,ppm,excluded)
    previous = {(f['side'],f['kind']) for f in before['findings'] if not f.get('within_tolerance')}
    if any((f['side'],f['kind']) not in previous or f['kind']=='retained_backing' and f['side']=='bottom'
           for f in verified['findings'] if not f.get('within_tolerance')):
        return None
    if {f['side'] for f in verified['unmeasured']} - {f['side'] for f in before['unmeasured']} - {'bottom'}:
        return None
    repair = dict(side='bottom',restored_mm=round(float(-adjustment.min())/ppm,3),
                  previous_gap_mm=round(old_gap,3),current_gap_at_least_mm=round(new_gap,3))
    return fixed,verified,repair,(ink_columns,retained)


def terminal_stroke(gray, ppm, opacity=None):
    """Separate an isolated vertical pen stroke from a continuous scanner shadow."""
    n = round(.32*ppm)
    top = np.median(gray[:n],axis=0)
    bottom = np.median(gray[-n:],axis=0)
    if (min(top[0],bottom[0])<110 or max(top[-1],bottom[-1])>90
            or np.max(abs(top-bottom))>55 or np.max(np.diff([top,bottom],axis=1))>25):
        return None
    # Subtract the side shadow measured on both flanks of the line.
    t = np.clip((np.arange(len(gray))[:,None]-n)/(len(gray)-2*n),0,1)
    ink = top+(bottom-top)*t-gray
    # Measure visible contrast, including partial coverage at a subpixel cut.
    if opacity is not None:
        ink = ink*(opacity/255.)
    rows = np.flatnonzero(ink.max(axis=1)>45)
    if (not .42*ppm<=len(rows)<=1.25*ppm or np.max(np.diff(rows))>1
            or rows[0]<=n or rows[-1]>=len(gray)-n-1):
        return None
    if ink[:,0].max()>32 or ink[:,-1].max()>26:
        return None
    # The darkest pixel of each stroke row must be inside the solid face.
    if opacity is not None and np.any(opacity[rows,ink[rows].argmax(axis=1)]<250):
        return None
    core = np.maximum(ink[rows],0)
    centre = core@np.arange(gray.shape[1])/core.sum(axis=1)
    if np.ptp(centre)>max(1.25,.06*ppm) or core.max(axis=1).mean()<49:
        return None
    profile = np.median(core,axis=0)
    if profile.max()<45:
        return None
    return rows,centre,profile


def intact_corner_type(path, scans, dpi, marks):
    """A horizontal caption can give two OCR alerts at the same shadowed corner."""
    from scan_paper_border_review import observations
    right = [m for m in marks if m['side']=='right']
    lower = [m for m in marks if m['side']=='bottom']
    if (len(right)!=1 or not lower or len(marks)!=len(lower)+1 or len(scans)!=1
            or not dpi or not 18<=dpi/25.4<=60
            or any(m['kind']!='tight_margin' for m in marks)
            or not right[0].get('text') or right[0].get('source_glyph_gap_mm',0)<=0):
        return False
    ppm = dpi/25.4
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8:
        return False
    h,w = image.shape[:2]
    start,end = right[0]['span_px']
    if not (h-2*ppm<=start<end<h and end-start>=.45*ppm and w>6*ppm and h>6*ppm):
        return False
    alpha = image[:,:,3]
    x = w-1-int(np.argmax(alpha[(start+end)//2,::-1]>=128))
    if x<w-.7*ppm or x<ppm:
        return False
    split = x-round(.21*ppm)
    y = h-int(np.argmax(alpha[::-1,split]>=250))
    if abs(y-1-end)>.18*ppm or y<3*ppm:
        return False
    shared = [m for m in lower if m['span_px'][1]>=split]
    if (len(shared)!=1 or shared[0].get('text')!=right[0]['text']
            or shared[0]['span_px'][0]>=split or abs(shared[0]['span_px'][1]-x)>1):
        return False
    cv.setRNGSeed(1)
    _,source = observations(image,scans,ppm,revision=True)
    if source is None:
        return False
    raw,covered,pad = source
    y0 = y-round(1.86*ppm)
    if x+1>=w:
        return False
    region = np.s_[y0:y,split:x+2]
    if not covered[pad:pad+h,pad:pad+w][region].all():
        return False
    src = cv.cvtColor(raw[pad:pad+h,pad:pad+w][region],cv.COLOR_BGR2GRAY)
    dst = cv.cvtColor(image[region],cv.COLOR_BGRA2GRAY)
    original, saved = terminal_stroke(src,ppm),terminal_stroke(dst,ppm,alpha[region])
    if original is None or saved is None:
        return False
    a,ac,ai = original
    b,bc,bi = saved
    # Compare visible width in pixel units after normalising for local shadow.
    # A shift between pixel grids can spread one stroke over adjacent samples.
    width_change = bi.sum()/bi.max()-ai.sum()/ai.max()
    if (max(abs(a[0]-b[0]),abs(a[-1]-b[-1]))>1 or abs(len(a)-len(b))>1
            or abs(np.median(ac)-np.median(bc))>.85 or abs(width_change)>.5
            or not .85<=bi.max()/ai.max()<=1.15
            or np.any((ai>=ai.max()/3) & (bi<bi.max()/3))
            or y0+a[0]<start-1 or y0+a[-1]>end):
        return False
    stroke = alpha[region][min(a[0],b[0]):max(a[-1],b[-1])+1,:-1]
    if stroke[:,:-1].min()<250 or stroke[:,-1].min()<128:
        return False
    # Only the independently verified corner is excluded from the two-scale
    # measurement. The checks overlap in a blank column beside the last stroke.
    rest = [dict(m,span_px=[m['span_px'][0],min(split,m['span_px'][1])]) for m in lower]
    gaps = intact_lower_type(path,scans,dpi,rest)
    if not gaps:
        return False
    return dict(bottom_clearance_px=min(gaps),source_width_px=round(float(ai.sum()/ai.max()),3),
                visible_width_px=round(float(bi.sum()/bi.max()),3),
                source_height_px=len(a),visible_height_px=len(b))


def intact_lower_type(path, scans, dpi, marks):
    """Corroborate a tight lower caption in the source and final PNG at two scales."""
    from scan_paper_border_review import observations
    if (not marks or len(scans) != 1 or not dpi or not 12 <= dpi/25.4 <= 60 or
            any(m['side'] != 'bottom' or m['kind'] != 'tight_margin' for m in marks)
            or not any(m.get('source_glyph_gap_mm', 0) > 0 for m in marks)):
        return None
    ppm = dpi/25.4
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        return None
    cv.setRNGSeed(1)
    edges, source = observations(image, scans, ppm, revision=True)
    if source is None:
        return None
    raw, covered, pad = source
    depth = edges[2].depth
    x = np.arange(len(depth))
    end = len(x)-1
    zero = round(.75*ppm)
    y = depth[None, :] + np.arange(-zero, round(2.2*ppm))[:, None]
    spans = [(end-m['span_px'][1], end-m['span_px'][0]) for m in marks]
    if any(a < 0 or b > end or b <= a for a,b in spans):
        return None
    active = np.zeros(len(x), bool)
    for a,b in spans:
        active[a:b+1] = True
    if (y[:,active].max() >= image.shape[0] or
            not covered[::-1,::-1][y[:,active]+pad,x[active]+pad].all()):
        return None
    band = raw[::-1,::-1][np.minimum(y,image.shape[0]-1)+pad,x+pad]
    gray = cv.cvtColor(band, cv.COLOR_BGR2GRAY)
    export = cv.cvtColor(image[::-1,::-1][np.clip(y,0,image.shape[0]-1),x],cv.COLOR_BGRA2GRAY)
    gaps = []
    for scale, threshold in ((.05,27), (.065,38)):
        blurred = cv.GaussianBlur(gray,(0,0),max(.8,scale*ppm))
        strokes = cv.morphologyEx(blurred,cv.MORPH_BLACKHAT,np.ones((1,round(1.7*ppm)|1),np.uint8))
        _,labels,stats,_ = cv.connectedComponentsWithStats(np.uint8(strokes >= threshold))
        _,_,width,height,area = stats.T
        letters = ((height >= .27*ppm) & (height <= 1.85*ppm) & (width >= .12*ppm)
                   & (width <= 2.4*ppm) & (area >= .034*ppm**2))
        letters[0] = False
        # Reject any plausible stroke crossing the cut, even a merged word.
        cross = np.intersect1d(labels[zero-1,active],labels[zero+2,active])
        if np.any(cross != 0):
            return None
        row,col = np.nonzero(letters[labels] & active)
        if not len(row) or row.min() <= zero:
            return None
        pixels = image[::-1,::-1][y[row,col],col]
        check = cv.GaussianBlur(export,(0,0),max(.8,scale*ppm))
        error = abs(check[row,col].astype(float)-blurred[row,col])
        if pixels[:,3].min()<250 or np.quantile(error,.95)>22 or np.corrcoef(check[row,col],blurred[row,col])[0,1] < .90:
            return None
        measured = []
        for a,b in spans:
            take = (col >= a) & (col <= b)
            if take.sum()<40 or np.ptp(col[take]) < min(.6*ppm,.35*(b-a)):
                return None
            measured.append(int(row[take].min()-zero))
        gaps.append(measured)
    return np.minimum(*gaps).tolist()


def recheck_lower_type(path, scans, dpi, audit, marks, excluded):
    """The side shadow trim may have changed the bottom corner since the first check."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from scan_paper_border_review import observations, save
    from scan_paper_face_confirmation import confirm_reported_paper_edges
    from scan_card_print_band import check_remaining
    if (len(scans)!=1 or not dpi or not marks or 'bottom' in excluded or
            not audit.get('card_shadow_repair') or audit.get('findings') or
            any(m['side']!='bottom' or m['kind']!='tight_margin' for m in marks) or
            {f['side'] for f in audit.get('unmeasured',())} != {'bottom'}):
        return audit
    image = cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8:
        return audit
    frames = []
    cv.setRNGSeed(1)
    edges, source = observations(image,scans,dpi/25.4,revision=True,registration=frames)
    if source is None or not frames:
        return audit
    result = recover_bottom_text(image,edges,source,frames[0],scans,marks,dpi/25.4,excluded)
    if result is None:
        return audit
    fixed, report, repair, _ = result
    with TemporaryDirectory(prefix='sleeve-print-check-') as folder:
        trial = Path(folder)/'check.png'
        if not cv.imwrite(str(trial),fixed,[cv.IMWRITE_PNG_COMPRESSION,1]):
            return audit
        report = confirm_reported_paper_edges(trial,scans,dpi,report,card=True,card_back=True)
        report = check_remaining(trial,scans,dpi,report,excluded,can_extend=False)
        if report['status']!='verified' or not intact_lower_type(trial,scans,dpi,marks):
            return audit
    save(Path(path),fixed,False)
    return dict(report, repaired=[*audit.get('repaired',()),dict(repair,kind='measured lower text')],
                card_shadow_repair=audit['card_shadow_repair'],
                size_mm=[round(n*25.4/dpi,1) for n in fixed.shape[1::-1]])
