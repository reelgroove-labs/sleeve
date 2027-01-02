"""Rectify a shallow source-measured booklet curl and recheck it against all TIFFs."""
from pathlib import Path
import hashlib, os, tempfile, shutil
import cv2 as cv
import numpy as np
from scan_booklet_material import aligned_band, tile_key, checked_tile_frame
from scan_paper_border import SIDES, backing_palette
from scan_vinyl_overlap import edge_mappings
from scan_booklet_backing import trace


def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pixel_hash(image):
    h = hashlib.sha256(str((image.shape[1], image.shape[0])).encode())
    for y in range(0, len(image), 64):
        h.update(np.ascontiguousarray(image[y:y+64]).tobytes())
    return h.hexdigest()


def omitted_stroke(band, distance, extent, pad, ppm):
    """Look for a continuous ink stroke between the cut and the measured paper edge."""
    # Work in each original tile. A fixed allowance for the scanner's mixed
    # transition can otherwise hide fine rules, even if the PNG matches the
    # source perfectly on the *inside* of the cut.
    cols = np.arange(len(extent))
    cut = np.ceil(pad - extent).astype(int)
    rows = cut[None] - np.arange(1, round(.5 * ppm) + 2)[:, None]
    paper = (rows > pad - distance) & (rows <= pad - extent - .5)
    strip = band[rows, cols, :3].astype(np.float32)
    inside = np.median(band[cut[None] + np.arange(1, 5)[:, None], cols, :3], axis=0)
    # A printed bar may end just inside the edge. Plain stock reappearing
    # beyond that bar is not a second, missing stroke.
    stock = np.median(band[pad+round(.6*ppm):pad+round(.9*ppm), :, :3], axis=0)
    backing = np.median(band[:round(.5 * ppm), :, :3], axis=0)
    distinct = ((np.abs(strip - inside).max(2) >= 75)
                & (np.abs(strip - stock).max(2) >= 50)
                & (np.abs(strip - backing).max(2) >= 40))
    ink = (paper & distinct).any(0)
    runs = np.flatnonzero(np.diff(np.r_[False, ink, False])).reshape(-1, 2)
    return any(b - a >= .5 * ppm for a, b in runs)


def profiles(image, scans, frames, side, ppm, *, extent=None):
    if len(scans) != len(set(scans)) or len(scans) < 2:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    t = SIDES.index(side)
    width = np.rot90(gray, t).shape[1]
    axis = edge_mappings(*gray.shape)[t]
    pad, inside = round(3.8*ppm), round(1.5*ppm)
    measured, checked = [], {}
    for name in scans:
        raw = cv.imread(str(name), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return None
        key = tile_key(name, scans)
        given = frames.get(key)
        frame = checked_tile_frame(cv.cvtColor(raw, cv.COLOR_BGR2GRAY), gray,
                                   np.ones(gray.shape, bool), given)
        if frame is None:
            return None
        checked[key] = frame.tolist()
        sample = aligned_band(raw, np.linalg.inv(frame) @ axis, pad, inside, width)
        if sample is not None:
            d, _, _ = trace(*sample, pad, ppm, backing_palette(raw))
            if extent is not None and omitted_stroke(sample[0], d, extent, pad, ppm):
                return None
            if np.isfinite(d).any():
                measured.append(d)
    if len(measured) < 2:
        return None
    d = np.stack(measured)
    nearest = np.fmin.reduce(d)
    if not np.isfinite(nearest).all() or np.sum(np.isfinite(d).sum(0) >= 2) < ppm:
        return None
    if np.nanmax(np.fmax.reduce(d) - nearest) > .8*ppm:
        return None
    return nearest, checked


def smooth_extent(distance, ppm):
    safe = np.maximum(0., distance-max(3, round(.12*ppm))).astype(np.float32)
    x = np.arange(len(safe), dtype=np.float32)
    for slope in (.015, .025, .035, .045, .055, .065):
        limited = np.minimum(np.minimum.accumulate(safe-slope*x)+slope*x,
                             np.minimum.accumulate((safe+slope*x)[::-1])[::-1]-slope*x)
        smooth = cv.GaussianBlur(limited[None], (0,0), max(1.,.20*ppm), borderType=cv.BORDER_REPLICATE)[0]
        extent = np.maximum(0., np.minimum(limited, smooth)).astype(np.float32)
        if np.max(distance-extent) <= .45*ppm:
            return extent
    return None


def source_points(x, y, model):
    ow, oh = model['original_size']
    nw, nh = model['output_size']
    t = SIDES.index(model['side'])
    back = np.linalg.inv(edge_mappings(nh, nw)[t])
    u = back[0,0]*x + back[0,1]*y + back[0,2]
    v = back[1,0]*x + back[1,1]*y + back[1,2]
    extent = np.interp(u, np.arange(len(model['extent'])), model['extent'])
    old_h = (oh, ow)[t%2]
    new_h = (nh, nw)[t%2]
    v = -extent + v*(old_h-1+extent)/(new_h-1)
    axis = edge_mappings(oh, ow)[t]
    return (axis[0,0]*u + axis[0,1]*v + axis[0,2]).astype(np.float32), (axis[1,0]*u + axis[1,1]*v + axis[1,2]).astype(np.float32)


def rectified_band(raw, frame, axis, outside, inside, width, model):
    """Project a strip on any finished edge through the curl into a raw tile."""
    col, row = np.meshgrid(np.arange(width), np.arange(-outside, inside))
    x, y = source_points(axis[0,0]*col + axis[0,1]*row + axis[0,2],
                         axis[1,0]*col + axis[1,1]*row + axis[1,2], model)
    pixels = cv.perspectiveTransform(np.stack((x,y), axis=2), np.linalg.inv(frame))
    u, v = pixels[:,:,0], pixels[:,:,1]
    h, w = raw.shape[:2]
    valid = (u >= 2) & (u < w-2) & (v >= 2) & (v < h-2)
    if not valid.any():
        return None
    return cv.remap(raw, u, v, cv.INTER_CUBIC), valid


def bends_straight_print(image, model, ppm):
    """Veto non-linear displacement of existing straight rules or rows of ink."""
    turn = SIDES.index(model['side'])
    gray = np.ascontiguousarray(np.rot90(cv.cvtColor(image, cv.COLOR_BGR2GRAY), turn))
    h, width = gray.shape
    new_h = model['output_size'][1 - turn % 2]
    # Fractional displacement of a horizontal rule at each column. The
    # opposite edge is fixed. A uniform tilt is distinct from a bowed line.
    scale = (new_h-1) / (h-1 + np.asarray(model['extent']))
    gap = max(1, round(.09*ppm))
    blur = cv.blur(gray, (max(1, round(.13*ppm)), 1))
    contrast = (cv.absdiff(blur[gap:], blur[:-gap]) >= 65).astype(np.uint8)
    joined = cv.morphologyEx(contrast, cv.MORPH_CLOSE,
                             np.ones((1, round(.65*ppm) | 1), np.uint8))
    joined = cv.morphologyEx(joined, cv.MORPH_OPEN,
                             np.ones((1, round(8*ppm) | 1), np.uint8))
    for y in np.flatnonzero(joined.any(axis=1)):
        spans = np.flatnonzero(np.diff(np.r_[0, joined[y], 0])).reshape(-1, 2)
        for a,b in spans:
            ink = np.flatnonzero(contrast[y,a:b]) + a
            if len(ink) < max(.25*(b-a), 3*ppm):
                continue
            moved = (h-1-y) * scale[ink]
            if np.ptp(moved) < .10*ppm:
                continue
            line = np.interp(ink, ink[[0,-1]], moved[[0,-1]])
            if np.quantile(abs(moved-line), .95) > .10*ppm:
                return True
    return False


def unwarp(image, model):
    t = SIDES.index(model['side'])
    view = np.ascontiguousarray(np.rot90(image, t))
    ow, oh = model['original_size']
    old_h = (oh, ow)[t%2]
    e = np.asarray(model['extent'], np.float32)[None]
    x = np.arange(view.shape[1], dtype=np.float32)[None]
    result = np.empty((old_h, view.shape[1], 3), np.uint8)
    for y in range(0, old_h, 128):
        yy = np.arange(y, min(old_h,y+128), dtype=np.float32)[:,None]
        sy = (yy+e)*(view.shape[0]-1)/(old_h-1+e)
        result[y:y+len(yy)] = cv.remap(view, np.broadcast_to(x,sy.shape),sy,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    return np.ascontiguousarray(np.rot90(result, -t))


def validate_model(model, shape, ppm):
    if model.get('version') != 1 or model.get('side') not in SIDES or not 12 <= ppm <= 78:
        return False
    try:
        ow, oh = map(int, model['original_size']); nw, nh = map(int, model['output_size'])
        t = SIDES.index(model['side']); e = np.asarray(model['extent'], np.float64)
        old_h, width = (oh,ow) if not t%2 else (ow,oh)
        new_h, new_w = (nh,nw) if not t%2 else (nw,nh)
        return (shape[:2] == (nh,nw) and len(e)==width==new_w and min(ow,oh)>80*ppm
                and np.isfinite(e).all() and e.min()>=0 and e.max()<=1.5*ppm
                and 0 < new_h-old_h <=1.5*ppm and np.max(np.abs(np.diff(e)))<=.066
                and np.max(np.abs((old_h-1+e)/(new_h-1)-1))<=.006)
    except (ValueError,TypeError,KeyError):
        return False


def detail_match(target, search, full, ppm):
    a=cv.cvtColor(target,cv.COLOR_BGR2GRAY)
    b=cv.cvtColor(search,cv.COLOR_BGR2GRAY)
    best=None
    # Compare print structure at more than one physical scale. Fine paper
    # fibres can differ between scans, while cast lighting affects low
    # frequencies. Require independently matching chroma as well.
    for sigma in (max(1.,.12*ppm),max(1.,.20*ppm)):
        aa=a-cv.GaussianBlur(a,(0,0),sigma)
        bb=b-cv.GaussianBlur(b,(0,0),sigma)
        if aa.std()<1.0 or bb.std()<1.0:continue
        score=cv.matchTemplate(bb,aa,cv.TM_CCOEFF_NORMED);score[~full]=-2
        _,peak,_,(x,y)=cv.minMaxLoc(score)
        if peak<.75:continue
        patch=search[y:y+len(target),x:x+target.shape[1]]
        ta=cv.cvtColor(np.uint8(np.clip(target,0,255)),cv.COLOR_BGR2LAB).astype(float)
        tb=cv.cvtColor(np.uint8(np.clip(patch,0,255)),cv.COLOR_BGR2LAB).astype(float)
        if np.max(abs(np.median(ta[:,:,1:]-tb[:,:,1:],axis=(0,1))))>8:continue
        if best is None or peak>best[2]:best=(x,y,float(peak))
    return best



def perimeter(image, scans, frames, model, ppm):
    h,w=image.shape[:2];depth=max(4,round(.65*ppm));step=max(8,round(1.*ppm));groups=[]
    for side in range(4):
        length=(w,h)[side%2];radius=2 if SIDES[side]==model['side'] else max(2,round(.5*ppm))
        u,v=np.meshgrid(np.arange(-radius,length+radius,dtype=np.float32),np.arange(-radius,depth+radius,dtype=np.float32))
        axis=edge_mappings(h,w)[side]
        x=axis[0,0]*u+axis[0,1]*v+axis[0,2];y=axis[1,0]*u+axis[1,1]*v+axis[1,2]
        sx,sy=source_points(x,y,model)
        target=np.ascontiguousarray(np.rot90(image,side)[:depth])
        groups.append(dict(x=sx,y=sy,radius=radius,native=target.astype(np.float32),lighting=np.zeros(length,bool),target=cv.GaussianBlur(target.astype(np.float32),(0,0),.9),
                           observed=np.zeros(length,bool),covered=np.zeros((depth,length),bool),best=np.full(length,np.inf)))
    for name in scans:
        raw=cv.imread(str(name),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:return None
        inv=np.linalg.inv(frames[tile_key(name,scans)]);rh,rw=raw.shape[:2]
        for g in groups:
            radius=g['radius'];denom=inv[2,0]*g['x']+inv[2,1]*g['y']+inv[2,2]
            x=(inv[0,0]*g['x']+inv[0,1]*g['y']+inv[0,2])/denom
            y=(inv[1,0]*g['x']+inv[1,1]*g['y']+inv[1,2])/denom
            valid=(x>=2)&(x<rw-2)&(y>=2)&(y<rh-2)
            g['covered'] |= valid[radius:radius+depth,radius:radius+len(g['observed'])]
            native=cv.remap(raw,x.astype(np.float32),y.astype(np.float32),cv.INTER_CUBIC).astype(np.float32)
            sample=cv.GaussianBlur(native,(0,0),.9)
            for lo in range(0,len(g['observed']),step):
                hi=min(len(g['observed']),lo+step);a=g['target'][:,lo:hi];b=sample[:,lo:hi+2*radius]
                coverage=cv.matchTemplate(valid[:,lo:hi+2*radius].astype(np.float32),np.ones(a.shape[:2],np.float32),cv.TM_CCORR)
                full=coverage>=np.prod(a.shape[:2])-.1
                if not full.any():continue
                aa=cv.cvtColor(a,cv.COLOR_BGR2GRAY);bb=cv.cvtColor(b,cv.COLOR_BGR2GRAY)
                if aa.std()>=8 and bb.std()>=8:
                    scores=cv.matchTemplate(bb,aa,cv.TM_CCOEFF_NORMED);scores[~full]=-2
                    _,score,_,(dx,dy)=cv.minMaxLoc(scores)
                    if score<.70:
                        scores=cv.matchTemplate(b,a,cv.TM_SQDIFF);scores[~full]=np.inf
                        _,_,(dx,dy),_=cv.minMaxLoc(scores)
                else:
                    scores=cv.matchTemplate(b,a,cv.TM_SQDIFF);scores[~full]=np.inf
                    _,_,(dx,dy),_=cv.minMaxLoc(scores)
                chosen=b[dy:dy+depth,dx:dx+hi-lo]
                bias=np.median(a-chosen,axis=(0,1));error=np.abs(a-chosen-bias)
                normal=np.max(abs(bias))<=26 and np.quantile(error,.95)<=25
                if min(aa.std(),bb.std())<8 and np.quantile(error,.95)>18:normal=False
                target_native=g['native'][:,lo:hi]
                source_native=native[dy:dy+depth,lo+dx:lo+dx+hi-lo]
                # Compare visible print contrast after equal interpolation.
                # Native halftone/fibre noise is not a lost-content test:
                # two subpixel samples of the same pale stock can differ.
                coarse_a=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
                coarse_b=cv.cvtColor(chosen,cv.COLOR_BGR2GRAY)
                if coarse_b.std()>=8 and coarse_a.std()<.25*coarse_b.std():normal=False
                if not normal:
                    # Correlation can lock onto a neighbouring halftone dot.
                    # Also test the direct colour match within the same tight
                    # geometric search, rather than accepting a poor NCC fit.
                    scores=cv.matchTemplate(b,a,cv.TM_SQDIFF);scores[~full]=np.inf
                    _,_,(dx,dy),_=cv.minMaxLoc(scores)
                    chosen=b[dy:dy+depth,dx:dx+hi-lo]
                    bias=np.median(a-chosen,axis=(0,1));error=np.abs(a-chosen-bias)
                    coarse_b=cv.cvtColor(chosen,cv.COLOR_BGR2GRAY)
                    limit=18 if min(coarse_a.std(),coarse_b.std())<8 else 25
                    normal=(np.max(abs(bias))<=26 and np.quantile(error,.95)<=limit
                            and not (coarse_b.std()>=8 and coarse_a.std()<.25*coarse_b.std()))
                if not normal:
                    detail=detail_match(target_native,native[:,lo:hi+2*radius],full,ppm)
                    if detail is None:continue
                    g['lighting'][lo:hi]=True
                g['observed'][lo:hi]=True;g['best'][lo:hi]=np.minimum(g['best'][lo:hi],np.mean(error))
        del raw
    return {SIDES[i]:dict(length_px=len(g['observed']),confirmed_px=int(g['observed'].sum()),
                          source_coverage_px=int(g['covered'].all(0).sum()),illumination_compensated_px=int(g['lighting'].sum()),registration_tolerance_px=g['radius'],
                          mean_error=round(float(np.mean(g['best'][g['observed']])),3) if g['observed'].any() else None,
                          unconfirmed_spans=np.flatnonzero(np.diff(np.r_[False,~g['observed'],False])).reshape(-1,2).tolist())
            for i,g in enumerate(groups)}


def verify_rectified_booklet(path, scans, model, ppm):
    fail=lambda text:dict(status='unmeasured',reason=text,findings=[],unmeasured=[],rectification=model)
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.dtype!=np.uint8 or image.shape[2] not in (3,4):
        return fail('Invalid rectified booklet PNG.')
    if image.shape[2]==4:
        if not (image[:,:,3]==255).all():return fail('The rectified booklet edge is no longer opaque.')
        image=image[:,:,:3]
    if not validate_model(model,image.shape,ppm):return fail('Invalid booklet rectification geometry.')
    if not scans or len(scans)!=len(set(scans)):return fail('Missing booklet sources.')
    try:
        keys=[tile_key(p,scans) for p in scans]
        if set(keys)!=set(model['source_hashes']) or any(file_hash(p)!=model['source_hashes'][k] for p,k in zip(scans,keys)):
            return fail('Booklet sources differ from the rectified export.')
        if pixel_hash(image)!=model['pixel_hash']:return fail('The saved rectified PNG has changed.')
        reference=unwarp(image,model)
        if bends_straight_print(reference,model,ppm):
            return fail('Straight print would bend with the proposed paper correction.')
        evidence=profiles(reference,scans,model['frames'],model['side'],ppm,extent=np.asarray(model['extent']))
        if evidence is None:return fail('Cannot confirm the original booklet edge after rectification.')
        d,checked=evidence;e=np.asarray(model['extent'])
        clearance=d-e
        if np.min(clearance)<.03*ppm or np.max(clearance)>.50*ppm:
            return fail('The rectified edge lies outside the measured paper margin.')
        observed=perimeter(image,scans,model['frames'],model,ppm)
        if observed is None or any(v['confirmed_px']!=v['length_px'] for v in observed.values()):
            return dict(fail('Some rectified booklet pixels do not match the TIFFs.'),perimeter=observed)
        # A match to the TIFF is not proof of paper: retained backing also
        # matches. Verify material on all four sides before replacing the PNG.
        from PIL import Image
        from scan_booklet_export import inspect_backing
        item = dict(scans=scans, booklet_source_frames=model['frames'])
        with Image.open(path) as png:
            warning, _ = inspect_backing(png, item, ppm, {}, model=model)
        if warning:
            return fail(warning)
        return dict(status='verified',findings=[],unmeasured=[],rectification=model,perimeter=observed,
                    source_edge_clearance_mm=[round(float(clearance.min()/ppm),3),round(float(clearance.max()/ppm),3)])
    except (OSError,ValueError,KeyError,cv.error,np.linalg.LinAlgError):
        return fail('Cannot read every original TIFF or its booklet geometry.')


def recover_curved_margin(path, scans, ppm, review, frames, stitch):
    findings=review.get('findings',[])
    if (review.get('rectification') or review.get('status')!='conflict' or review.get('unmeasured') or review.get('reason')
            or not findings or any(f['kind']!='missing_paper' for f in findings)
            or len({f['side'] for f in findings})!=1 or not frames or not stitch):return review
    side=findings[0]['side'];t=SIDES.index(side)
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2] not in (3,4):return review
    if image.shape[2]==4:
        if not (image[:,:,3]==255).all():return review
        image=image[:,:,:3]
    evidence=profiles(image,scans,frames,side,ppm)
    if evidence is None:return review
    distance,checked=evidence
    raw=cv.imread(stitch['path'],cv.IMREAD_UNCHANGED)
    if raw is None or raw.shape[2]!=4:return review
    view=np.ascontiguousarray(np.rot90(image,t));old_h,width=view.shape[:2]
    axis=np.linalg.inv(stitch['frame'])@edge_mappings(*image.shape[:2])[t]
    pad,inside=round(3.8*ppm),round(1.5*ppm)
    sample=aligned_band(raw,axis,pad,inside,width)
    if sample is None:return review
    d,_,_=trace(*sample,pad,ppm)
    if not np.isfinite(d).all() or np.max(abs(d-distance))>.8*ppm:return review
    distance=np.minimum(distance,d)
    e=smooth_extent(distance,ppm)
    if e is None:return review
    if e.max()<.35*ppm or np.ptp(e)<.15*ppm or np.max(distance-e)>.48*ppm:return review
    new_h=old_h+int(round(float(np.median(e))))
    if new_h<=old_h:return review
    model=dict(version=1,side=side,original_size=[image.shape[1],image.shape[0]],
               output_size=[image.shape[1],new_h] if t%2==0 else [new_h,image.shape[0]],
               extent=e.astype(float).tolist(),frames=checked,
               source_hashes={tile_key(p,scans):file_hash(p) for p in scans})
    if not validate_model(model,(model['output_size'][1],model['output_size'][0],3),ppm):return review
    if bends_straight_print(image, model, ppm):return review
    from scan_vinyl_booklet import printed_extension
    n=int(np.ceil(e.max()))
    strip=printed_extension(raw,view,axis,n,ppm,backed=True)
    if strip is None:return review
    canvas=np.concatenate((strip,view));del raw
    out=np.empty((new_h,width,3),np.uint8);x=np.arange(width,dtype=np.float32)[None]
    for y in range(0,new_h,128):
        yy=np.arange(y,min(new_h,y+128),dtype=np.float32)[:,None]
        sy=n-e[None]+yy*(old_h-1+e[None])/(new_h-1)
        out[y:y+len(yy)]=cv.remap(canvas,np.broadcast_to(x,sy.shape),sy.astype(np.float32),cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    output=np.ascontiguousarray(np.rot90(out,-t));model['pixel_hash']=pixel_hash(output)
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.png',delete=False) as f:trial=Path(f.name)
    try:
        shutil.copyfile(path,trial)
        from scan_paper_border_review import save
        save(trial,cv.cvtColor(output,cv.COLOR_BGR2BGRA),opaque=True)
        audited=verify_rectified_booklet(trial,scans,model,ppm)
        if audited['status']!='verified':return review
        os.replace(trial,path)
        audited.update(booklet_source_frames=checked,repaired=[*review.get('repaired',[]),dict(side=side,kind='source-measured booklet curl rectified',
                           maximum_source_recovery_px=round(float(e.max()),3),canonical_added_px=new_h-old_h)],
                       size_mm=[round(output.shape[1]/ppm,1),round(output.shape[0]/ppm,1)])
        return audited
    finally:trial.unlink(missing_ok=True)
