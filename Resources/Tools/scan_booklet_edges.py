"""Find the paper transition in the visible portion of a booklet scan."""

import cv2 as cv
import numpy as np


def paper_corner_fibres(band, covered, columns, zero, ppm):
    """Distinguish a small patch of exposed paper fibres from white backing."""
    result = np.zeros(len(columns),bool)
    radius = max(2,round(.13*ppm))
    radius_of_corner = round(1.7*ppm)
    before = slice(zero-round(2.15*ppm),zero-round(1.35*ppm))
    tip = slice(zero,zero+max(3,round(.18*ppm)))
    texture_at_tip = slice(zero,zero+max(4,round(.29*ppm)))
    beneath = slice(zero+round(.52*ppm),zero+round(.81*ppm))
    if before.start<0 or beneath.stop>len(band):
        return result
    width = band.shape[1]
    for left,right in ((0,min(width,radius_of_corner+radius)),
                       (max(0,width-radius_of_corner-radius),width)):
        choose = (columns>=left+radius) & (columns<right-radius)
        if not choose.any():
            continue
        x = columns[choose,None]-left+np.arange(-radius,radius+1)
        pixels = cv.cvtColor(band[:,left:right],cv.COLOR_BGR2LAB).astype(np.float32)
        detail = np.linalg.norm(pixels-cv.GaussianBlur(pixels,(0,0),max(.82,.05*ppm)),axis=2)
        light = pixels[:,:,0]
        backing = np.median(pixels[before][:,x],axis=(0,2))
        scatter = np.quantile(light[before][:,x],[.10,.90],axis=(0,2))
        at_tip = np.quantile(light[tip][:,x],[.35,.70],axis=(0,2))
        texture = np.median(detail[texture_at_tip][:,x],axis=(0,2))
        floor = np.quantile(detail[before][:,x],.85,axis=(0,2))
        core = np.median(light[beneath][:,x],axis=(0,2))
        observed = covered[before.start:beneath.stop,left:right][:,x].all(axis=(0,2))
        result[choose] = (observed & (backing[:,0]>=229.) & (np.linalg.norm(backing[:,1:]-128.,axis=1)<=7.)
                          & (scatter[1]-scatter[0]<=8.) & (at_tip[0]>=172.)
                          & (at_tip[1]<=backing[:,0]-6.) & (texture>=np.maximum(3.,3.*floor))
                          & (core<=at_tip[0]-42.))
    return result


def white_scanner_paper_edge(band, covered, palette, columns, zero, ppm):
    """Find a sharp transition from a calibrated white backing into paper."""
    chroma = np.linalg.norm(palette[:,1:]-128.,axis=1)
    result = np.full(len(columns),np.nan)
    if not ((palette[:,0]>=132.) & (chroma<=7.)).any():
        return result
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.15*ppm),sigmaY=max(.61,.025*ppm))[:,columns]
    valid = covered[:,columns]
    distance = np.arange(len(band))[:,None]-zero
    first = np.argmax(valid,axis=0)-zero
    exterior = (distance>=first+.08*ppm) & (distance<=first+.45*ppm) & (distance<=-.54*ppm) & valid
    count = exterior.sum(axis=0)
    lid = (profile*exterior[:,:,None]).sum(axis=0)/np.maximum(1,count)[:,None]
    neutral = (lid[:,0]>=221.) & (np.linalg.norm(lid[:,1:]-128.,axis=1)<=7.)
    flat = np.where(exterior,abs(profile[:,:,0]-lid[:,0]),0.).max(axis=0)<=14.
    calibrated = neutral & flat & (count>=max(3,round(.23*ppm)))
    body = np.median(profile[zero+max(2,round(.28*ppm)):zero+max(6,round(.92*ppm))],axis=0)
    radius = max(2,round(.09*ppm))
    rows = np.arange(radius,len(band)-2*radius)
    points = rows[:,None]-zero
    before, after, following = (profile[rows+step*radius] for step in (-1,1,2))
    delta = before-after
    strength = delta[:,:,0]+.72*np.linalg.norm(delta[:,:,1:],axis=2)
    contrast = np.linalg.norm(lid-body,axis=1)
    after_error = np.linalg.norm(after-body,axis=2)
    continued = np.linalg.norm(following-body,axis=2)
    outside_tone = np.linalg.norm(lid-before,axis=2)<=np.maximum(18.,.53*contrast)
    outside_tone &= before[:,:,0]>=lid[:,0]-np.maximum(17.,.49*contrast)
    inside_tone = np.linalg.norm(lid-after,axis=2)>=np.maximum(18,.60*contrast)
    inside_tone &= (after_error<=np.maximum(15.,.26*contrast)) & (continued<=np.maximum(15.,.26*contrast))
    supported = calibrated & (contrast>=24.) & outside_tone & inside_tone
    supported &= (points>=first+.52*ppm) & (points>=-2.25*ppm) & (points<=.39*ppm)
    supported &= valid[rows-radius] & valid[rows+2*radius]
    score = np.where(supported,strength-.35*after_error,-np.inf)
    best = score.argmax(axis=0)
    measured = score[best,np.arange(len(columns))]>=15.
    result[measured] = points[best[measured],0]
    return result


def white_backing_dark_booklet_face(band, covered, columns, zero, ppm):
    """Measure a dark sheet where the white-to-paper transition is visibly soft."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.18*ppm),sigmaY=.70)[:,columns]
    valid = covered[:,columns]
    depth = np.arange(len(band))[:,None]-zero
    first = valid.argmax(axis=0)-zero
    anchor = (depth>=first+.10*ppm) & (depth<=np.minimum(first+.58*ppm,-.68*ppm)) & valid
    count = anchor.sum(axis=0)
    lid = (profile*anchor[:,:,None]).sum(axis=0)/np.maximum(1,count)[:,None]
    white = (lid[:,0]>=229.) & (np.linalg.norm(lid[:,1:]-128.,axis=1)<=7.)
    body = np.median(profile[zero+max(2,round(.31*ppm)):zero+max(5,round(.76*ppm))],axis=0)
    contrast = lid[:,0]-body[:,0]
    darkness = (lid[:,0]-profile[:,:,0])/np.maximum(1,contrast)
    window = (depth>=-1.82*ppm) & (depth<=.42*ppm) & valid
    onset = window & (darkness>=.17)
    paper = window & (darkness>=.70)
    first_dark = onset.argmax(axis=0)
    face = paper.argmax(axis=0)
    thickness = face-first_dark
    rows = np.arange(len(band))[:,None]
    interval = (rows>=first_dark) & (rows<=face+max(2,round(.20*ppm)))
    following = (rows>=face) & (rows<=face+max(2,round(.19*ppm)))
    rises = np.diff(darkness,axis=0)
    fall = np.where(interval[1:] & interval[:-1],np.maximum(-rises,0.),0.).sum(axis=0)
    stable = np.where(anchor,abs(profile[:,:,0]-lid[:,0]),0.).max(axis=0)
    supported = white & (count>=max(3,round(.25*ppm))) & (stable<=14.) & (contrast>=65.)
    supported &= onset.any(axis=0) & paper.any(axis=0) & (thickness>=0) & (thickness<=.40*ppm)
    supported &= (first_dark-zero>=first+.50*ppm) & (fall<=.18)
    supported &= (np.where(following,darkness,1.).min(axis=0)>=.57) & np.where(interval,valid,True).all(axis=0)
    return np.where(supported,face-zero,np.nan)


def blank_booklet_stock(band, covered, columns, face, zero, ppm):
    """Prove that the retained and omitted pixels belong to the same unprinted stock."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    filtered = cv.GaussianBlur(lab,(0,0),max(1.,.12*ppm),sigmaY=.70)
    profile = filtered[:,columns]
    reference = np.median(profile[zero+max(2,round(.19*ppm)):zero+max(5,round(.75*ppm))],axis=0)
    pale = (reference[:,0]>=222.) & (np.linalg.norm(reference[:,1:]-128.,axis=1)<=7.3)
    difference = profile-reference
    correct_hue = np.linalg.norm(difference[:,:,1:],axis=2)<=7.
    detail = np.linalg.norm(lab-filtered,axis=2)
    texture = cv.blur(detail,(max(3,round(.19*ppm)|1),1))[:,columns]
    y = np.arange(len(profile))[:,None]-zero
    inspected = (y>=face+.14*ppm) & (y<=.24*ppm)
    flat = np.where(inspected,abs(difference[:,:,0])<=27.,True).all(axis=0)
    rise = np.diff(profile[:,:,0],axis=0)
    adjoining = inspected[:-1] & inspected[1:]
    dim = np.where(inspected,difference[:,:,0],0.).min(axis=0)
    down = np.where(adjoining,np.maximum(-rise,0.),0.).sum(axis=0)
    up = np.where(adjoining,np.maximum(rise,0.),0.).sum(axis=0)
    peak = np.where(adjoining,np.maximum(rise,0.),0.).max(axis=0)
    diffuse = (dim>=-60.) & (down<=4.+.19*up) & (peak<=.38*np.maximum(12.,up))
    blank = np.where(inspected,correct_hue & (texture<=5.2) & covered[:,columns],True).all(axis=0)
    # Keep a bright horizontal rule or a dark graphic from passing as a
    # uniform shade. Diffuse brightness across the paper can still vary.
    light = profile[:,:,0]
    curvature = abs(light[2:]-2.*light[1:-1]+light[:-2])
    quiet = np.where(inspected[:-2] & inspected[2:],curvature<=8.,True).all(axis=0)
    observed = (face>=-2.20*ppm) & (face<=-.16*ppm) & (inspected.sum(axis=0)>=max(4,round(.23*ppm)))
    return np.where(pale & observed & blank & quiet & (flat | diffuse),face,np.nan)


def quiet_white_exterior(band, covered, palette, columns, zero, ppm):
    """Look for printed detail in the full white strip outside a proposed cut."""
    calibrated = (palette[:,0]>=137.) & (np.linalg.norm(palette[:,1:]-128.,axis=1)<=5.)
    if not calibrated.any():
        return np.zeros(len(columns),bool)
    first = max(0,zero-round(2.15*ppm))
    last = zero-max(1,round(.055*ppm))
    lab = cv.cvtColor(band[first:last],cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.09*ppm),sigmaY=.62)
    white = (profile[:,:,0]>=238.) & (np.linalg.norm(profile[:,:,1:]-128.,axis=2)<=4.6)
    quiet = np.linalg.norm(lab-profile,axis=2)<=5.3
    undecorated = ((white & quiet & covered[first:last]).mean(axis=0)>=.99).astype(np.uint8)
    # Inspect the spaces between sampled columns too.
    undecorated = cv.erode(undecorated[None],np.ones((1,max(3,round(.18*ppm)|1)),np.uint8))[0]
    return undecorated[columns]>0


def visible_booklet_face_at_cut(band, covered, columns, face, zero, ppm):
    """Resolve a close optical edge by checking the actual first retained pixel row."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(max(3,round(.16*ppm)|1),1),max(.70,.07*ppm))[:,columns]
    surface = profile[zero]
    inside = profile[zero+max(2,round(.22*ppm)):zero+max(4,round(.62*ppm))]
    outside = profile[zero-round(2.40*ppm):zero-round(1.80*ppm)]
    ink_tone = np.median(inside,axis=0)
    backing = np.median(outside,axis=0)
    contrast = np.linalg.norm(ink_tone-backing,axis=1)
    stock_difference = np.linalg.norm(surface-ink_tone,axis=1)
    backing_difference = np.linalg.norm(surface-backing,axis=1)
    visible = covered[zero,columns] & covered[zero-round(2.30*ppm),columns]
    return (visible & (contrast>=23.) & (stock_difference<=np.maximum(12.,.31*contrast))
            & (backing_difference>=.70*contrast) & (face>=-.22*ppm) & (face<=.22*ppm))


def white_backing_at_booklet_cut(band, covered, columns, zero, ppm):
    """Bound the edge where white backing continues almost up to the visible print."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab, (0, 0), max(1., .14*ppm), sigmaY=.64)[:, columns]
    valid = covered[:, columns]
    depth = np.arange(len(band))[:, None]-zero
    exterior = (depth >= -1.42*ppm) & (depth <= -.50*ppm+.15)
    sampled = (exterior & valid).sum(axis=0) >= max(4, round(.62*ppm))
    anchor = (depth >= -1.33*ppm) & (depth <= -.80*ppm) & valid
    backing = (profile*anchor[:, :, None]).sum(axis=0)/np.maximum(1, anchor.sum(axis=0))[:, None]
    white = (backing[:, 0] >= 233.) & (np.linalg.norm(backing[:, 1:]-128., axis=1) <= 6.4)
    chroma = np.linalg.norm(profile[:, :, 1:]-backing[:, 1:], axis=2)
    darkness = backing[:, 0]-profile[:, :, 0]
    quiet = np.where(exterior & valid, (darkness <= 15.) & (chroma <= 6.5), True).all(axis=0)
    core = profile[zero+1:zero+max(4, round(.31*ppm))]
    visible_print = ((darkness[zero] >= 29.) & (core[:, :, 0].mean(axis=0) <= backing[:, 0]-30.)
                     & (np.linalg.norm(profile[zero]-profile[zero+1], axis=1) <= 24.))
    return sampled & white & quiet & visible_print & valid[zero]


def unprinted_booklet_shadow(band, covered, columns, face, zero, ppm):
    """Follow a measured pale margin through a diffuse shadow without losing ink."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab, (0, 0), max(1., .15*ppm), sigmaY=.70)[:, columns]
    depth = np.arange(len(band))[:, None]-zero
    body = np.median(profile[zero+max(2,round(.33*ppm)):zero+max(6,round(1.05*ppm))], axis=0)
    pale = (body[:, 0]>=222.) & (np.linalg.norm(body[:, 1:]-128.,axis=1)<=5.3)
    inspected = (depth >= face+.24*ppm) & (depth <= .26*ppm)
    sampled = inspected.sum(axis=0) >= max(5,round(.24*ppm))
    difference = profile-body
    chroma = np.linalg.norm(difference[:, :, 1:], axis=2)
    light = difference[:, :, 0]
    fine = lab-cv.GaussianBlur(lab,(max(3,round(.24*ppm)|1),1),max(.70,.055*ppm))
    texture = cv.blur(np.linalg.norm(fine,axis=2),(max(3,round(.15*ppm)|1),1))[:, columns]
    stock = ((chroma <= 8.2) & (texture <= 6.5) & (light >= -139.) & (light <= 25.) & covered[:,columns])
    quiet = np.where(inspected,stock,True).all(axis=0)
    step = np.diff(profile[:,:,0],axis=0)
    adjoining = inspected[1:] & inspected[:-1]
    rise = np.where(adjoining,np.maximum(step,0.),0.).sum(axis=0)
    fall = np.where(adjoining,np.maximum(-step,0.),0.).sum(axis=0)
    peak = np.where(adjoining,abs(step),0.).max(axis=0)
    dark = np.where(inspected,-light,0.).max(axis=0)
    even = np.where(inspected,abs(light)<=32.,True).all(axis=0)
    diffuse = (fall <= 6.5+.32*rise) & (peak <= 17.) & ((dark<=75.) | (rise>=.55*dark))
    return np.where(pale & sampled & quiet & (even | diffuse) & (face>=-2.45*ppm) & (face<=-.17*ppm),face,np.nan)


def pale_booklet_face_after_shadow(band, covered, columns, zero, ppm):
    """Find pale paper after a dark strip that retains the scanner backing hue."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.16*ppm),sigmaY=.70)[:,columns]
    valid = covered[:,columns]
    depth = np.arange(len(band))[:,None]-zero
    first = valid.argmax(axis=0)-zero
    anchor = (depth>=first+.08*ppm) & (depth<=np.minimum(first+.43*ppm,-1.16*ppm)) & valid
    count = anchor.sum(axis=0)
    backing = (profile*anchor[:,:,None]).sum(axis=0)/np.maximum(1,count)[:,None]
    hue = backing[:,1:]-128.
    tint = np.linalg.norm(hue,axis=1)
    body = np.median(profile[zero+max(2,round(.30*ppm)):zero+max(5,round(.75*ppm))],axis=0)
    light = profile[:,:,0]
    difference = np.linalg.norm(profile[:,:,1:]-body[:,1:],axis=2)
    calibrated = (tint>=12.) & (backing[:,0]>=130.) & (count>=max(3,round(.23*ppm)))
    pale = (body[:,0]>=228.) & (np.linalg.norm(body[:,1:]-128.,axis=1)<=5.3)
    reaches_paper = ((depth>=-1.6*ppm) & (depth<=.35*ppm) & valid
                     & (light>=body[:,0]-18.) & (difference<=6.5))
    steady = cv.boxFilter(reaches_paper.astype(np.float32),-1,(1,max(3,round(.21*ppm)|1)),
                          normalize=True,borderType=cv.BORDER_CONSTANT)>=.86
    joins = reaches_paper & steady
    end = joins.argmax(axis=0)
    edge = end-zero
    shade = (depth>=edge-.60*ppm) & (depth<=edge-.14*ppm) & valid
    darkest = np.where(shade,light,255.).argmin(axis=0)
    dark = light[darkest,np.arange(len(end))]
    tone = profile[darkest,np.arange(len(end)),1:]-body[:,1:]
    projected = (tone*hue).sum(axis=1)/np.maximum(1.,tint)
    cast = (projected>=2.8) & (projected>=.52*np.linalg.norm(tone,axis=1))
    fading = (depth>=darkest-zero) & (depth<=edge)
    slope = np.diff(light,axis=0)
    down = np.where(fading[1:] & fading[:-1],np.maximum(-slope,0.),0.).sum(axis=0)
    up = np.where(fading[1:] & fading[:-1],np.maximum(slope,0.),0.).sum(axis=0)
    rises = (body[:,0]-dark>=45.) & (end-darkest>=.18*ppm) & (down<=5.4+.22*up)
    supported = pale & calibrated & joins.any(axis=0) & cast & rises & (shade.sum(axis=0)>=max(5,round(.28*ppm)))
    return np.where(supported,edge,np.nan)


def booklet_edge_exposure(band, covered, columns, face, zero, ppm, *, white_face=None):
    """Measure whether calibrated backing stays lit up to a registered paper edge."""
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab, (0, 0), max(1., .20*ppm), sigmaY=.75)[:, columns]
    valid = covered[:, columns]
    depth = np.arange(len(band))[:, None] - zero
    start = np.argmax(valid, axis=0) - zero
    exterior = (valid & (depth >= start + .05*ppm)
                & (depth <= np.minimum(start + .43*ppm, face - .49*ppm)))
    flank = valid & (depth >= face-.38*ppm) & (depth <= face-.15*ppm)
    count = exterior.sum(axis=0)
    backing = (profile*exterior[:, :, None]).sum(axis=0)/np.maximum(1, count)[:, None]
    chroma = np.linalg.norm(backing[:, 1:]-128., axis=1)
    calibrated = (chroma >= 12.) & (backing[:, 0] >= 100.)
    if white_face is not None:
        calibrated |= white_face & (chroma <= 7.) & (backing[:, 0] >= 221.)
    observed = (calibrated & (count >= max(2, round(.105*ppm)))
                & (flank.sum(axis=0) >= max(2, round(.16*ppm))))
    darker = backing[:, 0]-profile[:, :, 0]
    hue = np.linalg.norm(profile[:, :, 1:]-backing[:, 1:], axis=2)
    drop = np.max(np.where(flank, darker, 0.), axis=0)
    shift = np.max(np.where(flank, hue, 0.), axis=0)
    clear = observed & (drop <= 16.) & (shift <= 6.5)
    shadow = observed & (drop >= 38.)
    return clear, shadow


def merge_booklet_paper_faces(readings, exposures, ppm):
    """Use a clean view only when the overlapping, competing view has a cast shadow."""
    positions = np.stack(readings)
    earliest = np.fmin.reduce(positions)
    latest = np.fmax.reduce(positions)
    agreed = np.where(latest-earliest <= .30*ppm, earliest, np.nan)
    if len(readings) < 2:
        return agreed, np.full_like(agreed, np.nan)
    clear, shadow = np.moveaxis(np.asarray(exposures), 1, 0)
    lit = np.where(clear, positions, np.nan)
    lit_near = np.fmin.reduce(lit)
    lit_far = np.fmax.reduce(lit)
    usable = (clear.any(axis=0) & shadow.any(axis=0) & ((clear | shadow | ~np.isfinite(positions)).all(axis=0))
              & (lit_far-lit_near <= .13*ppm) & (latest-earliest <= .78*ppm))
    overlap = np.where(usable, lit_near, np.nan)
    return np.where(usable, overlap, agreed), overlap


def booklet_leaf_after_dark_gap(band, covered, columns, outer, zero, ppm):
    """Find the sharp upper page beyond a softer, shadow-separated lower leaf."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    sample = cv.GaussianBlur(lab,(0,0),max(1.,.15*ppm),sigmaY=.70)[:,columns]
    light = sample[:,:,0]
    valid = covered[:,columns]
    depth = np.arange(len(band))[:,None]-zero
    far = (depth>=outer-1.42*ppm) & (depth<=outer-.69*ppm) & valid
    count = far.sum(axis=0)
    backdrop = (sample*far[:,:,None]).sum(axis=0)/np.maximum(1,count)[:,None]
    tinted = ((backdrop[:,0]>=138.) & (np.linalg.norm(backdrop[:,1:]-128.,axis=1)>=12.)
              & (count>=max(4,round(.27*ppm))))
    body = np.median(sample[zero+max(2,round(.23*ppm)):zero+max(5,round(.71*ppm))],axis=0)
    eligible = ((depth>=outer+.42*ppm) & (depth<=outer+1.50*ppm) & (depth<=.075*ppm) & valid)
    valley = np.where(eligible,light,255.).argmin(axis=0)
    row_no = np.arange(len(columns))
    roller = sample[valley,row_no]
    gap = valley-zero
    below = (depth>=gap-.43*ppm) & (depth<=gap-.19*ppm) & (depth>=outer+.09*ppm) & valid
    lower = np.where(below,light,0.).max(axis=0)
    difference = np.linalg.norm(sample[:,:,1:]-body[:,1:],axis=2)
    rays = ((depth>=gap+.13*ppm) & (depth<=gap+.59*ppm) & valid
            & (light>=body[:,0]-18.) & (difference<=10.5))
    stable = cv.boxFilter(rays.astype(np.float32),-1,(1,max(3,round(.15*ppm)|1)),
                          normalize=True,borderType=cv.BORDER_CONSTANT)>=.67
    matches = rays & stable
    top = matches.argmax(axis=0)
    top_edge = top-zero
    detail = np.linalg.norm(lab-cv.GaussianBlur(lab,(0,0),max(.82,.05*ppm)),axis=2)
    detail = cv.blur(detail,(max(3,round(.21*ppm)|1),1))[:,columns]
    lower_detail = (detail*below).sum(axis=0)/np.maximum(1,below.sum(axis=0))
    body_detail = np.median(detail[zero+max(3,round(.24*ppm)):zero+max(5,round(.68*ppm))],axis=0)
    optical = (tinted & eligible.any(axis=0) & matches.any(axis=0) & (top_edge>=outer+.50*ppm)
               & (body[:,0]>=173.) & (np.linalg.norm(body[:,1:]-backdrop[:,1:],axis=1)>=13.)
               & (below.sum(axis=0)>=max(3,round(.14*ppm)))
               & (lower-roller[:,0]>=31.) & (body[:,0]-roller[:,0]>=43.))
    visible = optical & (body_detail>=np.maximum(3.1,1.30*lower_detail))
    if len(columns)<4:
        return np.full(len(columns),np.nan)
    step = np.median(np.diff(columns))
    span = max(3,round(5.5*ppm/step)|1)
    coherent = cv.blur(visible.astype(np.float32)[None],(span,1))[0]>=.69
    # Where the drop between leaves is very distinct, the locally observed
    # edge can also be used for a short patch. Require the same depth on the
    # neighbouring measurements so a single dark mark cannot qualify.
    short = max(7,round(1.8*ppm/step)|1)
    neighbourhood = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(visible,top_edge,np.nan),(short//2,short//2),constant_values=np.nan),short)
    consistent = np.sum(abs(neighbourhood-top_edge[:,None])<=.11*ppm,axis=1)>=.69*short
    deep_gap = (body[:,0]-roller[:,0]>=74.) & (lower-roller[:,0]>=56.)
    shoulder = max(1,round(.55*ppm/step))
    certified = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(consistent & visible,top_edge,np.nan),shoulder,constant_values=np.nan),2*shoulder+1)
    nearby = np.sum(abs(certified-top_edge[:,None])<=.085*ppm,axis=1)>=2
    short_trace = (optical & deep_gap & (consistent | nearby)
                   & (body_detail>=np.maximum(3.1,1.12*lower_detail)))
    return np.where((visible & coherent) | short_trace,top_edge,np.nan)


def booklet_upper_leaf_edge(band, covered, columns, outer, zero, ppm):
    """Find a paper-fibre ridge separating a top leaf from another sheet beneath it."""
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.11*ppm),sigmaY=.56)[:,columns]
    light = profile[:,:,0]
    y = np.arange(max(12,zero-round(1.60*ppm)),min(len(band)-12,zero+round(.48*ppm)+1))
    radius = max(2,round(.09*ppm))
    offsets = np.arange(radius+2,radius+round(.24*ppm)+2)
    if not len(y) or y[0]-offsets[-1]<0 or y[-1]+offsets[-1]>=len(band):
        return np.full(len(columns),np.nan)
    before = np.mean(light[y[:,None]-offsets],axis=1)
    inside = np.mean(light[y[:,None]+offsets],axis=1)
    prominence = np.minimum(light[y]-before,light[y]-inside)
    relative = y[:,None]-zero
    valid = covered[:,columns]
    distance = np.arange(len(band))[:,None]-zero
    first = valid.argmax(axis=0)-zero
    exterior = valid & (distance>=first+.10*ppm) & (distance<=np.minimum(first+.50*ppm,-1.30*ppm))
    count = exterior.sum(axis=0)
    background = (profile*exterior[:,:,None]).sum(axis=0)/np.maximum(1,count)[:,None]
    dye = np.linalg.norm(background[:,1:]-128.,axis=1)
    calibrated = ((background[:,0]>=222.) | ((background[:,0]>=135.) & (dye>=12.)))
    calibrated &= count>=max(4,round(.23*ppm))
    off_backing = ((background[:,0]-light>=31.) | (np.linalg.norm(profile[:,:,1:]-background[:,1:],axis=2)>=10.))
    sustained = cv.boxFilter(off_backing.astype(np.float32),-1,(1,max(3,round(.24*ppm)|1)),
                             normalize=True,borderType=cv.BORDER_CONSTANT)>=.86
    proper_transition = (sustained & valid & (distance>=first+.58*ppm) & (distance<=-.38*ppm))
    outside = np.where(calibrated & proper_transition.any(axis=0),
                       proper_transition.argmax(axis=0)-zero,np.nan)
    outer = np.where(np.isfinite(outer),outer,outside)
    before_rows = y-max(3,round(.30*ppm))
    after_rows = y+max(3,round(.30*ppm))
    # The scanner-to-stack transition and the upper leaf must be separate.
    # A bright scanner edge, or just a highlight at the same edge, is not a ridge.
    separate = (relative-outer>=.34*ppm) & (relative-outer<=1.96*ppm)
    narrow = np.minimum(light[y]-light[before_rows],light[y]-light[after_rows])
    visible = valid[before_rows] & valid[after_rows]
    rank = np.where(separate & (narrow>=14.) & visible,prominence,-np.inf)
    best = rank.argmax(axis=0)
    peak = rank[best,np.arange(len(columns))]
    location = relative[best,0]
    result = np.where(peak>=23.,location,np.nan)
    if len(columns)<4:
        return result
    window = max(3,round(5.4*ppm/np.median(np.diff(columns)))|1)
    detected = np.isfinite(result)
    local = cv.blur(detected[None].astype(np.float32),(window,1))[0]
    # A printed mark can resemble a white fibre locally. The raised edge
    # remains a coherent ridge over several millimetres of the same sheet.
    strong = detected & (local>=.73)
    anchors = np.flatnonzero(strong)
    result = np.where(strong,result,np.nan)
    if len(anchors)>2:
        hi = np.searchsorted(anchors,np.arange(len(columns)))
        previous = anchors[np.maximum(0,hi-1)]
        following = anchors[np.minimum(len(anchors)-1,hi)]
        expected = np.interp(columns,columns[anchors],result[anchors])
        supported = ((columns[following]-columns[previous])<=45.*ppm) & (hi>0) & (hi<len(anchors))
        # A low ridge between measured stretches must still be visible in
        # the TIFF. The edge model narrows where to look, never fills it in.
        close = (abs(relative-expected)<=.16*ppm) & (relative-outer>=.31*ppm) & (relative-outer<=2.75*ppm)
        weak_score = np.where(close & (narrow>=10.) & visible,prominence,-np.inf)
        best_weak = weak_score.argmax(axis=0)
        weak = (weak_score[best_weak,np.arange(len(columns))]>=12.) & supported
        result = np.where(weak & ~strong,relative[best_weak,0],result)
    return result


def dark_booklet_face(profile, valid, calibrated, background, zero, ppm):
    """Distinguish a dark paper face from a tinted shadow on the scanner backing."""
    light = profile[:, :, 0]
    depth = np.arange(len(profile))[:, None] - zero
    body = np.median(profile[zero+max(2, round(.18*ppm)):zero+round(.71*ppm)], axis=0)
    lid = background[:, 1:] - body[:, 1:]
    dye = np.linalg.norm(lid, axis=1)
    tint = ((profile[:, :, 1:]-body[:, 1:])*lid).sum(axis=2) / np.maximum(1., dye**2)
    same_paper = np.linalg.norm(profile[:, :, 1:]-body[:, 1:], axis=2) <= 5.2
    dark = (light <= body[:, 0]+17.) & same_paper & (tint <= .30) & valid
    # The paper colour must continue from the transition through the cut.
    # An appreciable light ridge between the two indicates a lower leaf.
    window = max(3, round(.16*ppm)|1)
    stable = cv.boxFilter(dark.astype(np.float32), -1, (1,window), normalize=True,
                         borderType=cv.BORDER_CONSTANT) >= .78
    later = np.arange(len(light)) < min(len(light),zero+round(.20*ppm))
    body_run = np.logical_and.accumulate((stable | ~later[:,None])[::-1],axis=0)[::-1]
    near = (depth >= -1.65*ppm) & (depth <= .10*ppm)
    reaches = body_run & near
    first = reaches.argmax(axis=0)
    columns = np.arange(len(body))
    baseline = light[first,columns]
    before = (depth >= first-zero-.47*ppm) & (depth <= first-zero-.16*ppm) & valid
    separation = (tint >= .46) & (light >= baseline+13.) & before
    shaded = (light < body[:,0]-33.) & (depth >= first-zero) & (depth <= .22*ppm) & valid
    # Position the boundary in the transition itself. The renderer applies
    # its own safety margin, so reporting the fully dark plateau would
    # systematically lose the same strip at every low-contrast edge.
    approach = (depth >= first-zero-.32*ppm) & (depth <= first-zero) & valid
    relative_light = (background[:,0]-light)/np.maximum(1.,background[:,0]-body[:,0])
    entry = approach & (relative_light>=.63) & (tint<=.57)
    found = (calibrated & (background[:,0]>=137.) & (body[:,0]<=139.) & (dye>=7.)
             & (background[:,0]-body[:,0]>=55.) & reaches.any(axis=0) & entry.any(axis=0)
             & (separation.sum(axis=0)>=max(2,round(.09*ppm))) & ~shaded.any(axis=0))
    return np.where(found,entry.argmax(axis=0)-zero,np.nan)


def scanner_paper_edge(band, covered, palette, columns, zero, ppm, *, folded=None):
    """Measure a coloured scanner backing and the sharper transition past its shadow."""
    colours = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.]
    result = np.full(len(columns),np.nan)
    if not len(colours):
        return result
    valid = covered[:,columns]
    distance = np.arange(len(band))[:,None]-zero
    exterior = np.argmax(valid,axis=0)-zero
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    profile = cv.GaussianBlur(lab,(0,0),max(1.,.16*ppm),sigmaY=max(.61,.025*ppm))[:,columns]
    outer = ((distance>=exterior+.09*ppm) & (distance<=exterior+.36*ppm)) & valid
    count = np.maximum(1,outer.sum(axis=0))
    background = (profile*outer[:,:,None]).sum(axis=0)/count[:,None]
    hue = background[:,1:]
    spread = np.linalg.norm(profile[:,:,1:]-hue,axis=2)
    calibrated = np.linalg.norm(hue[:,None]-colours[None,:,1:],axis=2).min(axis=1)<=5.
    calibrated &= (count>=max(3,round(.20*ppm))) & (exterior<-.45*ppm)
    calibrated &= (np.sum(outer & (spread<=4.2),axis=0)>=.80*count)

    radius = max(2,round(.105*ppm))
    rows = np.arange(radius,len(band)-2*radius)
    points = rows[:,None]-zero
    previous = profile[rows-radius]
    current = profile[rows+radius]
    next_ink = profile[rows+2*radius]
    difference = current-previous
    shift = np.linalg.norm(difference[:,:,1:],axis=2)
    further = profile[zero+max(2,round(.36*ppm)):zero+max(5,round(.88*ppm))]
    inside = np.median(further,axis=0)
    away = np.linalg.norm(current[:,:,1:]-hue,axis=2)
    stays_away = np.linalg.norm(next_ink[:,:,1:]-hue,axis=2)
    inward_colour = np.linalg.norm(current[:,:,1:]-inside[:,1:],axis=2)
    brightness_rise = difference[:,:,0]
    contrast = np.linalg.norm(inside[:,1:]-hue,axis=1)
    optical_transition = ((shift>=6.5) | (brightness_rise>=27.)) & (away>=7.)
    # A cast shadow can deepen freely with distance from the scanner lid.
    # Its far side still has backing chroma, and it is not the first paper.
    shadow = (brightness_rise<0.) & (shift<10.) & (current[:,:,0]<72.)
    before_chroma = np.linalg.norm(previous[:,:,1:]-hue,axis=2)
    evidence = (calibrated & optical_transition & ~shadow
                & (before_chroma<=np.maximum(8.7,.67*contrast))
                & (stays_away>=7.) & (inward_colour<=np.maximum(8.,.70*contrast))
                & (points>=exterior+.48*ppm) & (points>=-2.22*ppm) & (points<=.55*ppm)
                & valid[rows-radius] & valid[rows+2*radius])
    strength = shift + .30*np.maximum(0.,brightness_rise) + .13*abs(brightness_rise) - .45*inward_colour
    quality = np.where(evidence,strength,-np.inf)
    best = quality.argmax(axis=0)
    supported = quality[best,np.arange(len(columns))]>=9.
    result[supported] = points[best[supported],0]
    light = profile[:,:,0]
    white = ((inside[:,0]>=232.) & (np.linalg.norm(inside[:,1:]-128.,axis=1)<=5.2))
    inner_distance = distance-result
    dipping = (inner_distance>=.16*ppm) & (inner_distance<=1.05*ppm) & valid
    valley = np.where(dipping,light,255.).argmin(axis=0)
    dark = light[valley,np.arange(len(columns))]
    flank = profile[valley,np.arange(len(columns)),1:]-inside[:,1:]
    lid_tint = hue-inside[:,1:]
    tint = (flank*lid_tint).sum(axis=1)/np.maximum(1.,np.linalg.norm(lid_tint,axis=1))
    scanner_cast = (tint>=2.6) & (tint>=.52*np.linalg.norm(flank,axis=1))
    lip = (inner_distance>=.06*ppm) & (distance < valley-zero-.09*ppm) & valid
    rim = np.where(lip,light,0.).max(axis=0)
    level = inside[:,0]
    # A thin raised lip sometimes casts a second shadow on a pale page.
    # Identify the bright lip, the dark dip, and a diffuse return to the
    # same white stock before choosing the inner cut.
    body = (light>=level-11.) & (np.linalg.norm(profile[:,:,1:]-inside[:,1:],axis=2)<=5.6)
    body &= valid & (distance >= valley-zero+.14*ppm)
    run = cv.boxFilter(body.astype(np.float32),-1,(1,max(3,round(.30*ppm)|1)),
                       normalize=True,borderType=cv.BORDER_CONSTANT)
    stable = body & (run>=.90)
    reaches_stock = stable.any(axis=0)
    stock_start = stable.argmax(axis=0)
    rise = stock_start-valley
    recovery = (distance>valley-zero) & (distance<=stock_start-zero)
    peak_rise = np.where(recovery[1:],np.maximum(0.,np.diff(light,axis=0)),0.).max(axis=0)
    soft = peak_rise<=.47*np.maximum(1.,level-dark)
    layered = (white & supported & reaches_stock & soft & scanner_cast & (level-dark>=40.) & (rim>=level-19.)
               & (rise>=.20*ppm) & (rise<=.85*ppm) & (stock_start-zero<=.42*ppm))
    # Require the same dip along the edge, so a mark inside the printing
    # is never treated as diffuse shading beside the paper.
    run_width = max(3,round(5.5*ppm/max(1,np.median(np.diff(columns))))|1)
    continuous = cv.blur(layered[None].astype(np.float32),(run_width,1))[0]>=.71
    at_fold = layered & continuous
    result[at_fold] = stock_start[at_fold]-zero
    # When a soft drop leaves the backing hue continuously, the old
    # derivative test can miss an otherwise visible sheet of dark paper.
    dark_face = dark_booklet_face(profile, valid, calibrated, background, zero, ppm)
    width = max(3,round(4.*ppm/max(1,np.median(np.diff(columns))))|1)
    continuous = cv.blur(np.isfinite(dark_face)[None].astype(np.float32),(width,1))[0]>=.69
    # Both detectors can see the same soft edge at slightly different
    # depths. Use the same inner reading in overlapping TIFFs.
    same_transition = ~np.isfinite(result) | (abs(result-dark_face)<=.36*ppm)
    result = np.where(continuous & same_transition,dark_face,result)
    if folded is not None:
        folded[at_fold] = result[at_fold]
        # A rounded end of the fold can move the outer optical peak. The
        # paired white ridges and the diffuse dip must still exist in the TIFF.
        lip_rows = (distance>=-1.31*ppm) & (distance<=-.59*ppm) & valid
        dip_rows = (distance>=-.57*ppm) & (distance<=.025*ppm) & valid
        fold_lip = np.where(lip_rows,light,0.).max(axis=0)
        dip_row = np.where(dip_rows,light,255.).argmin(axis=0)
        dip_level = light[dip_row,np.arange(len(columns))]
        collar = (distance>=.06*ppm) & (distance<=.46*ppm) & valid
        finish = np.where(collar,light,0.).max(axis=0)
        slope = np.diff(light,axis=0)
        rising = ((distance[:-1]>=dip_row-zero) & (distance[:-1]<=.45*ppm))
        rise_max = np.where(rising,np.maximum(slope,0.),0.).max(axis=0)
        dye = np.linalg.norm(inside[:,1:]-128.,axis=1)
        profile_fold = (calibrated & (fold_lip>=235.) & (inside[:,0]>=215.) & (dye<=5.2)
                        & (fold_lip-dip_level>=54.) & (finish-dip_level>=46.)
                        & (finish>=inside[:,0]-11.) & (rise_max<=.55*np.maximum(1.,finish-dip_level)))
        stable_profile = cv.blur(profile_fold[None].astype(np.float32),(run_width,1))[0]>=.80
        visible_stock = collar & (light>=inside[:,0]-11.)
        extra_fold = profile_fold & stable_profile & visible_stock.any(axis=0) & ~np.isfinite(folded)
        folded[extra_fold] = visible_stock.argmax(axis=0)[extra_fold]-zero
    return result
