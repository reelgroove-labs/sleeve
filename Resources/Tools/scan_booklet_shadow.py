"""Use the unshadowed overlap of two TIFFs without moving a booklet cut."""

import cv2 as cv
import numpy as np


def print_detail(image):
    gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY).astype(np.float32)
    return cv.GaussianBlur(gray,(0,0),.55)-cv.GaussianBlur(gray,(0,0),2.1)


def registration_radius(ppm):
    return max(1, round(.18*ppm))


def overlap_inside_depth(ppm):
    # Round each measurement independently, just as the sampler does.
    return max(round(2.55*ppm), round(2.4*ppm) + registration_radius(ppm))


def overlap_registration(shaded, bright, valid, ppm):
    """Measure a local shift from print beyond the shadow, not from its edge."""
    shaded_detail,bright_detail = print_detail(shaded),print_detail(bright)
    radius = registration_radius(ppm)
    half = round(1.05*ppm)
    start,stop = round(.88*ppm),round(2.08*ppm)
    clearance = half+radius
    matches = []
    for x in range(clearance,len(valid)-clearance,max(1,round(.94*ppm))):
        if not valid[x-clearance:x+clearance].all():
            continue
        pattern = shaded_detail[start:stop,x-half:x+half]
        if pattern.std()<3.:
            continue
        search = bright_detail[start-radius:stop+radius,x-clearance:x+clearance]
        _,score,_,(x2,y2) = cv.minMaxLoc(cv.matchTemplate(search,pattern,cv.TM_CCOEFF_NORMED))
        if score>=.54:
            matches.append((x,x2-radius,y2-radius))
    if len(matches)<8:
        return None
    matches = np.asarray(matches)
    shift = np.rint(np.median(matches[:,1:],axis=0)).astype(int)
    agrees = np.max(abs(matches[:,1:]-shift),axis=1)<=1
    anchors = matches[agrees,0]
    if len(anchors)<.70*len(matches) or np.ptp(anchors)<8.*ppm:
        return None
    return shift,anchors


def overlap_shadow_weight(safe, gain, edge, ppm):
    """Fade inside supported runs, with no rectangular patch boundary."""
    sections = safe & (np.mean(gain[edge],axis=0)>=36.)
    count,labels,stats,_ = cv.connectedComponentsWithStats(sections.astype(np.uint8)[None],connectivity=4)
    large = stats[:,cv.CC_STAT_AREA]>=6.5*ppm
    large[0] = False
    certain = large[labels]
    if count==1 or not certain.any():
        return None
    expanded = cv.dilate(certain.astype(np.uint8),np.ones((1,max(3,round(2.5*ppm)|1)),np.uint8))[0]>0
    changes = np.diff(np.pad((safe & expanded).astype(np.int8),1))
    along = np.zeros(len(safe),np.float32)
    for start,stop in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        offset = np.arange(stop-start)+.5
        distance = np.minimum(offset,stop-start-offset)
        amount = np.clip(distance/(1.45*ppm),0.,1.)
        along[start:stop] = amount**2*(3.-2.*amount)
    depth = np.clip(1.-(np.arange(len(gain))-.23*ppm)/(.61*ppm),0.,1.)
    return along*(depth**2*(3.-2.*depth))[:,None]*np.clip((gain-5.)/32.,0.,1.)


def replace_shadowed_booklet_strip(output, shadowed, clear, outside, columns, ppm):
    """Use a registered, lit TIFF for the shadowed pixels of the same paper."""
    shade,shade_covered,outer,_,in_shadow = shadowed
    bright,bright_covered,face,in_light,_ = clear
    depth = round(2.4*ppm)
    if (len(output)<depth or outside<0 or min(len(shade),len(bright))<outside+depth
            or shade.shape[:2]!=shade_covered.shape or bright.shape[:2]!=bright_covered.shape
            or shade.shape[1]!=output.shape[1] or bright.shape[1]!=output.shape[1]):
        return None
    positions = np.arange(output.shape[1])
    two_views = (in_light & in_shadow & np.isfinite(outer) & (face<=-.30*ppm)
                 & (abs(outer-face)<=1.2*ppm))
    covered = shade_covered[outside:outside+depth] & bright_covered[outside:outside+depth]
    known = (np.interp(positions,columns,two_views,left=0,right=0)>=.99) & covered.all(axis=0)
    if np.count_nonzero(known)<9.*ppm:
        return None
    shaded = shade[outside:outside+depth]
    brighter = bright[outside:outside+depth]
    placement = overlap_registration(shaded,brighter,known,ppm)
    if placement is None:
        return None
    (dx,dy),anchors = placement
    if outside+dy < 0 or outside+dy+depth > len(bright):
        return None
    index = np.searchsorted(anchors,positions)
    left = anchors[np.maximum(index-1,0)]
    right = anchors[np.minimum(index,len(anchors)-1)]
    near_match = np.minimum(abs(positions-left),abs(positions-right))<=11.7*ppm
    rows = (outside+dy+np.arange(depth))[:,None]
    scan_columns = positions+dx
    native_columns = np.clip(scan_columns,0,len(positions)-1)
    donor = bright[rows,native_columns].astype(np.float32)
    old = output[:depth].astype(np.float32)
    soft_old,soft_donor,soft_shade = [cv.GaussianBlur(data,(0,0),1.25)
                                    for data in (old,donor,shaded.astype(np.float32))]
    core = slice(round(.87*ppm),round(1.9*ppm))
    difference = soft_old[core]-soft_donor[core]
    correction = cv.GaussianBlur(np.median(difference,axis=0)[None],(0,0),max(1.,.75*ppm))[0]
    restored = np.clip(donor+correction,0,255)
    error = cv.blur(np.mean(abs(difference-correction),axis=(0,2))[None],
                    (max(3,round(.60*ppm)|1),1))[0]
    same_print = (abs(correction).max(axis=1)<=21.) & (error<=9.)

    # The stitched pixels can already include some of the brighter TIFF.
    # Accept that transition if the observed colours match the same mixture.
    edge = slice(0,max(3,round(.38*ppm)))
    exposed = cv.GaussianBlur(restored,(0,0),1.25)[edge]-soft_shade[edge]
    observed = soft_old[edge]-soft_shade[edge]
    fraction = np.clip(np.sum(exposed*observed,axis=(0,2))/np.maximum(np.sum(exposed**2,axis=(0,2)),1.),0.,1.)
    agrees = np.mean(abs(observed-exposed*fraction[None,:,None]),axis=(0,2))<=18.
    supported = bright_covered[rows,native_columns].all(axis=0)
    safe = known & near_match & same_print & agrees & (scan_columns==native_columns) & supported
    gain = cv.GaussianBlur((restored-old)@np.float32([.114,.587,.299]),(0,0),max(1.,.12*ppm))
    weight = overlap_shadow_weight(safe,gain,edge,ppm)
    if weight is None:
        return None
    if not (weight>.55).any():
        return None
    mixed = old*(1.-weight[:,:,None])+restored*weight[:,:,None]
    return np.rint(mixed).astype(np.uint8)
