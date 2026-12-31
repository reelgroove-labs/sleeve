"""Measure short unresolved stretches directly in the registered source tile."""
from pathlib import Path

import cv2 as cv
import numpy as np
from scan_booklet_raster import raster_entries
from scan_booklet_material import aligned_band, tile_key
from scan_vinyl_overlap import edge_mappings

SIDES=('top','right','bottom','left')


def backing_colours(strip):
    b,g,r=strip.astype(np.float32).transpose(2,0,1)
    return (b-r>10)&(b-g>14), (r-b>33)&(g-b>26)&(g>150)&(abs(r-g)<45)


def transition(band,zero,ppm,printed):
    width=band.shape[1]
    # Require the coloured backing beyond the edge. A dark inner page or a
    # white scanner lid cannot supply this evidence.
    far,near=(2.5,1.9) if printed else (1.35,.85)
    outer=band[zero-round(far*ppm):zero-round(near*ppm)].astype(float)
    if not len(outer):
        return None
    tones=backing_colours(outer)
    dye=int(np.argmax([m.mean() for m in tones]))
    if tones[dye].mean()<.8:
        return None
    if printed:
        x,y=raster_entries(band,np.ones(band.shape[:2],bool),zero,ppm,verify_exterior=True)
        valid=np.isfinite(y)
        if valid.sum()<12 or valid.mean()<.77:
            return None
        values=y[valid]
        if (values.min() < -round(.5*ppm) or np.median(values)>0
                or np.percentile(values,95)>.1*ppm
                or np.diff(np.r_[0,x[valid],width]).max()>.95*ppm):
            return None
        return ('booklet printed raster measured at the finished cut',values)
    strip=band[zero-round(.67*ppm):zero+round(.6*ppm)].astype(float)
    backing=backing_colours(strip)[dye]
    # Backing, then an unprinted edge shadow, then blank paper. Refuse any
    # local ink or colour rather than trusting an average over the span.
    y0=round(.67*ppm)
    if not backing[:3].all() or backing[y0:].any():
        return None
    end=len(strip)-1-np.argmax(backing[::-1],axis=0)
    paper=strip[np.arange(len(strip))[:,None]>end+1]
    if not len(paper):
        return None
    # Allow for quantisation at a blank boundary only when the *whole*
    # intervening strip is light neutral paper, with no dark ink or dye.
    blank=np.min(paper)>=175 and np.max(np.ptp(paper,axis=1))<=25
    limit=round((.60 if blank else .56)*ppm)
    if (np.min(end)<y0-limit or np.max(end)>=y0 or
            np.min(paper)<125 or np.percentile(np.ptp(paper,axis=1),99)>28
            or np.percentile(strip[y0+3:],1)<230):
        return None
    if np.percentile(np.abs(np.diff(strip[y0:],axis=1)),99)>12:
        return None
    return ('the TIFF shows only unprinted booklet stock under the shadow',end-y0)


def dark_margin(bands, saved, zero, ppm):
    """Distinguish a dark solid bleed from scanner shadow on a short gap."""
    if len(bands)<2 or np.percentile(saved,99)>65:
        return None
    offsets=[]
    for band in bands:
        region=band[zero-round(1.6*ppm):zero+len(saved)].astype(float)
        cut=len(region)-len(saved)
        b,g,r=region.transpose(2,0,1)
        violet=(b-r>10)&(b-g>14)&(r>110)
        if not np.all(violet[:round(.35*ppm)].mean(axis=0)>.8) or violet[cut:].any():
            return None
        # The edge must be close, continuous and followed by solid ink.
        y=np.argmax(np.max(region,axis=2)<95,axis=0)
        if y.min()<cut-.85*ppm or y.max()>cut or np.ptp(y)>.35*ppm:
            return None
        if np.percentile(region[cut:],99)>108 or np.median(abs(region[cut:]-saved))>11:
            return None
        offsets.append(y-cut)
    spread=np.ptp(offsets,axis=0)
    if np.median(spread)>.50*ppm or np.max(spread)>.65*ppm:
        return None
    # At least one sharp exposure must show an uninterrupted dark margin.
    for band in bands:
        inner=band[zero-round(.12*ppm):zero+len(saved)]
        if np.percentile(inner,98)<62 and np.max(np.mean(inner>118,axis=(0,2)))<.15:
            return ('solid dark printed margin confirmed in overlapping TIFFs',np.ravel(offsets))
    return None


def verify_short_spans(path,scans,review,frames,ppm):
    return measure_spans(path,scans,review,frames,ppm,allow_recovery=True)


def measure_spans(path,scans,review,frames,ppm,*,allow_recovery,image=None):
    if not frames or review.get('status') not in ('conflict','unmeasured') or review.get('reason') or not 10<=ppm<=78:
        return review
    gaps=review.get('unmeasured',[])
    failures=review.get('findings',[])
    pending=gaps+failures
    if not pending or len(pending)>3 or any(f.get('kind')!='missing_paper' for f in failures):
        return review
    if any(not f.get('span_px') or f.get('side') not in SIDES for f in pending):
        return review
    side=pending[0]['side']
    if any(f['side']!=side or not 1*ppm<=f['span_px'][1]-f['span_px'][0]<=12*ppm for f in pending):
        return review
    recovered=any(r.get('kind')=='original booklet edge recovered' and r.get('side')==side
                  for r in review.get('repaired',[]))
    if image is None:
        image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2] not in (3,4) or image.dtype!=np.uint8:
        return review
    turn=SIDES.index(side)
    view=np.rot90(image,turn)
    mapping=edge_mappings(*image.shape[:2])[turn]
    zero=round(3*ppm)
    inside=round(1.3*ppm)
    confirmations=[]
    for f in pending:
        lo,hi=f['span_px']
        if not 0<=lo<hi<=view.shape[1] or view.shape[0]<inside:
            return review
        # The PNG canvas may extend past a slanted or antialiased edge.
        # Sample the TIFF and the delivered colours at the *same* visible cut.
        cuts=np.zeros(hi-lo,dtype=int)
        if view.shape[2]==4:
            visible=view[:zero+inside,lo:hi,3]>=128
            cuts=visible.argmax(axis=0)
            if (not visible.any(axis=0).all() or cuts.max()>len(visible)-inside
                    or not visible[cuts+np.arange(round(ppm))[:,None],np.arange(hi-lo)].all()):
                return review
        saved=view[cuts+np.arange(round(ppm))[:,None],np.arange(lo,hi),:3]
        evidence=[]
        bands=[]
        recoverable=True
        dark=f in gaps and np.percentile(saved,99)<65
        far=2.55 if f in failures else (1.6 if dark else 1.35)
        for source in dict.fromkeys(scans):
            frame=frames.get(tile_key(source,scans))
            if frame is None:
                return review
            try:
                inv=np.linalg.inv(frame)@mapping@np.array([[1,0,lo],[0,1,0],[0,0,1.]])
            except (ValueError,np.linalg.LinAlgError):
                return review
            raw=cv.imread(str(source),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            if raw is None:
                return review
            sample=aligned_band(raw,inv,zero,inside,hi-lo,cut=cuts)
            del raw
            if sample is None:
                continue
            band,covered=sample
            if not covered[zero:zero+len(saved)].any():
                continue
            # Outside the TIFF, interpolation padding is not evidence.
            if not covered[zero-round(far*ppm):].all():
                return review
            inner=band[zero:zero+len(saved)]
            if np.median(abs(saved.astype(float)-inner))>18:
                return review
            bands.append(band)
            # Only the exposures used for this span count. A subsequent
            # TIFF may cover only the scanner background. Require enough
            # exterior in every contributor before trying the old canvas.
            recoverable &= bool(covered[zero-round(far*ppm)-int(cuts.max()):].all())
        if not bands:
            return review
        if dark:
            found=dark_margin(bands,saved,zero,ppm)
            if found is None:
                return review
            evidence.append(found)
        elif not recovered:
            return review
        for band in ([] if evidence else bands):
            if f in gaps and np.percentile(saved[3:],1)<232:
                return review
            found=transition(band,zero,ppm,f in failures)
            if found is None:
                # A cut which only passes at the canvas edge is not verified.
                # If genuine raster can be restored, try the actual TIFF colours.
                if (allow_recovery and len(pending)==1 and f in failures and cuts.any()
                        and recoverable
                        and cuts.max()<=.2*ppm
                        and np.all(cuts==cuts[0])
                        and transition(band,zero-int(cuts[0]),ppm,True) is not None):
                    return recheck_mask(path,image,scans,review,frames,side,ppm)
                return review
            evidence.append(found)
        if not evidence:
            return review
        depths=np.concatenate([v for _,v in evidence])/ppm
        confirmations.append(dict(side=side,span_px=[lo,hi],basis=evidence[0][0],
                                  depth_mm=[round(float(t),3) for t in (depths.min(),depths.max())]))
    return dict(review,status='verified',findings=[],unmeasured=[],
                confirmed_sections=review.get('confirmed_sections',[])+confirmations)


def recheck_mask(path,image,scans,review,frames,side,ppm):
    from scan_booklet_mask import recover_mask
    from scan_vinyl_booklet import audit_booklet_recovery
    from scan_paper_border_review import save
    fixed=recover_mask(image,scans,frames,side,ppm)
    if fixed is None:
        return review
    # Require both the original disputed stretch and a new four-side review
    # to pass at the visible cut. No candidate can trigger another recovery.
    if measure_spans(path,scans,review,frames,ppm,allow_recovery=False,image=fixed)['status']!='verified':
        return review
    audited=audit_booklet_recovery(fixed,scans,frames,side,ppm,None,registered_print=True)
    if audited is None or audited[0].get('reason'):
        return review
    repaired=review.get('repaired',[])
    checked=measure_spans(path,scans,dict(audited[0],repaired=repaired),frames,ppm,
                          allow_recovery=False,image=fixed)
    if checked['status']!='verified' or checked.get('findings') or checked.get('unmeasured'):
        return review
    gain=int(np.count_nonzero(fixed[:,:,3]>image[:,:,3]))
    if gain==0:
        return review
    save(Path(path),fixed,opaque=False)
    correction=dict(side=side,kind='visible booklet raster recovered from registered TIFFs',area_px=gain)
    height,width=fixed.shape[:2]
    return dict(checked,repaired=[*repaired,correction],booklet_source_frames=frames,
                side_lengths=dict(zip(SIDES,(width,height,width,height))),
                size_mm=[round(width/ppm,1),round(height/ppm,1)])
