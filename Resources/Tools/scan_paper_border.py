"""Verify the final paper boundary independently of the selected crop routine."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


SIDES = ('top', 'right', 'bottom', 'left')


@dataclass
class Edge:
    depth: np.ndarray
    columns: np.ndarray
    offsets: np.ndarray
    valid: np.ndarray
    backing: np.ndarray
    paper: np.ndarray


def remove_ink_transitions(offsets, depth, columns, valid, ppm):
    """Reject an isolated inward/in-ink signal if the measured shoulders agree."""
    absolute = depth[columns]+offsets
    steps = np.diff(np.r_[False, valid & (offsets > .11*ppm), False])
    spans = np.flatnonzero(steps).reshape(-1,2)
    result = valid.copy()
    for a,b in spans:
        left,right = columns[a],columns[b-1]
        if right-left > 6.*ppm:
            continue
        before = valid & (columns>=left-3.1*ppm) & (columns<=left-.3*ppm)
        after = valid & (columns>=right+.3*ppm) & (columns<=right+3.1*ppm)
        if min(before.sum(),after.sum())<8:
            continue
        shoulders=before|after
        anchors=np.column_stack((columns[shoulders],absolute[shoulders])).astype('float32')
        vx,vy,x,y=cv.fitLine(anchors,cv.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<1e-5:
            continue
        slope=vy/vx
        expected=y+slope*(columns-x)
        if np.quantile(abs(expected[shoulders]-absolute[shoulders]),.85)>.14*ppm:
            continue
        result[a:b] &= absolute[a:b]-expected[a:b]<.17*ppm
    return result


def backing_palette(raw):
    """Use colours observed at the scan perimeter to distinguish paper from ink."""
    colours = []
    for turn in range(4):
        edge = np.rot90(raw, turn)
        band = edge[2:max(5,round(.008*edge.shape[0])), ::4]
        lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype('float32')
        lab[:,:,0] *= .64
        for sample in np.array_split(lab,8,axis=1):
            rgb = sample.reshape(-1,3)
            if not len(rgb):
                continue
            centre = np.median(rgb,axis=0)
            if np.median(np.linalg.norm(rgb-centre,axis=1)) < 9.:
                colours.append(centre)
    return np.asarray(colours,dtype='float32').reshape(-1,3)


def backing_distance(colour, palette):
    delta = colour[:,None]-palette[None]
    # A cast shadow can darken the same sheet without changing its hue.
    # Do not let a lighter print line borrow that tolerance.
    lightness=delta[:,:,0]
    lightness[lightness<0] *= .33
    return np.linalg.norm(delta,axis=2).min(axis=1)


def matching_material(first, exterior, palette):
    """Recognize the adjacent backing, including its own dark cast shadow."""
    exterior = exterior.copy()
    exterior[:,0] /= .64
    difference = first-exterior[:,None]
    chroma = np.linalg.norm(difference[:,:,1:],axis=2)
    lightness = difference[:,:,0]
    direct = ((chroma <= 7.) & (lightness >= -24.) & (lightness <= 10.)).all(axis=1)
    strong = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>26.]
    if not len(strong):
        return direct
    # A shadow changes brightness strongly. Require the same saturated
    # backing hue both outside and across the first retained pixels.
    hue = exterior[:,1:]-128.
    local = first[:,:,1:]-128.
    dot = (local*hue[:,None]).sum(axis=2)
    energy = np.square(hue).sum(axis=1)
    magnitude = np.linalg.norm(local,axis=2)*np.sqrt(energy[:,None])
    match = (dot >= .92*magnitude) & (dot >= .34*energy[:,None]) & (lightness <= -27.)
    exterior[:,0] *= .64
    shadow = (energy >= 24.**2) & (backing_distance(exterior,strong) <= 14.) & match.all(axis=1)
    return direct | shadow


def measure_side(raw, coverage, mask, turn, pad, ppm, palette):
    """Measure the local transition from surrounding material to the paper face."""
    rotated = np.rot90(mask, turn)
    depth = rotated.argmax(axis=0)
    visible = rotated.any(axis=0)
    return measure_oriented_side(np.rot90(raw,turn),np.rot90(coverage,turn),depth,visible,pad,pad,ppm,palette)


def measure_oriented_side(raw, coverage, depth, visible, top, left, ppm, palette):
    """Measure an oriented side whose first mask row has the given source origin."""
    step = max(1, round(.075*ppm))
    margin = max(3, round(.13*ppm))
    columns = np.arange(margin, len(depth)-margin, step)
    distance = np.arange(-round(2.0*ppm), round(1.0*ppm)+1)
    yy = depth[columns, None]+top+distance
    xx = columns[:, None]+left
    lo, hi = int(yy.min()), int(yy.max())+1
    viewed = raw[lo:hi]
    samples = cv.cvtColor(viewed, cv.COLOR_BGR2LAB).astype('float32')
    lab = cv.GaussianBlur(samples, (0,0), max(.9,.083*ppm), sigmaY=max(.75,.038*ppm))
    lab[:,:,0] *= .64
    profile = lab[yy-lo,xx]
    exterior = np.median(profile[:, distance < -1.35*ppm], axis=1)
    interior = np.median(profile[:, distance > .57*ppm], axis=1)
    delta = (interior-exterior)
    contrast = np.linalg.norm(delta,axis=1)
    projection = np.sum((profile-exterior[:,None])*delta[:,None],axis=2)
    projection /= np.maximum(contrast[:,None]**2,1.)
    outer = np.linalg.norm(profile-exterior[:,None],axis=2)
    inner = np.linalg.norm(profile-interior[:,None],axis=2)
    radius = max(1, round(.09*ppm))
    window = np.arange(2*radius,len(distance)-3*radius)
    movement = projection[:,window+radius]-projection[:,window-radius]
    candidate = ((projection[:,window-radius] < .47)
                 & (projection[:,window+radius] > .52)
                 & (projection[:,window+2*radius] > .50)
                 & (movement >= .19)
                 & (outer[:,window-radius] < np.maximum(13.,.58*contrast[:,None]))
                 & (inner[:,window+radius] < np.maximum(15.,.66*contrast[:,None])))
    weight = movement - .13*outer[:,window-radius]/np.maximum(contrast[:,None],1.)
    pick = np.where(candidate,weight,-1.).argmax(axis=1)
    p = window[pick]
    j = np.arange(len(columns))
    # Interpolate within the supported contrast transition rather than quantizing
    # a real sloping cut to a different integer row on each sample.
    before = projection[j,p-radius]
    after = projection[j,p+radius]
    fraction = np.clip((.56-before)/np.maximum(.05,after-before),0,1)
    offsets = distance[p]-radius+2*radius*fraction
    present = coverage[yy,xx].all(axis=1)
    confirmed = visible[columns] & present & (contrast >= 11.) & candidate.any(axis=1)
    zero = len(distance) - 1 - int(distance[-1])
    retained = outer[:,zero] < np.maximum(9.,.42*contrast)
    if len(palette):
        confirmed &= backing_distance(exterior,palette) <= 20.
        # A transition from light paper to its own ink also looks like an
        # outline. The material still inside the export must itself match
        # the scan backing before we are allowed to cut it off.
        # A patch of ink may occasionally have the exact backing colour.
        # The path immediately before the cut must still be backing, too.
        band=profile[:,zero-max(3,round(.43*ppm)):zero+1]
        distance=backing_distance(band.reshape(-1,3),palette).reshape(band.shape[:2])
        retained &= distance.max(axis=1)<=21.
        # Compare the first retained pixels to the backing immediately
        # outside this edge. The global palette can also match a pale
        # paper rim or a strip of print, especially beside a cast shadow.
        cut = yy[:, zero]-lo
        tangent = max(1, round(.07*ppm))
        normal = np.arange(max(1, round(.055*ppm))+1)
        across = np.arange(-tangent, tangent+1)
        first_pixels = samples[cut[:,None,None]+normal[None,:,None],
                               columns[:,None,None]+left+across[None,None,:]]
        first = np.median(first_pixels, axis=2)
        on_same_sheet = matching_material(first,exterior,palette)
        # An inward transition into ink is not a measurement of the
        # outer paper boundary when the cut itself is on different material.
        confirmed &= ~((offsets > .115*ppm) & retained & ~on_same_sheet)
        retained &= on_same_sheet
    else:
        confirmed[:] = False
    confirmed = remove_ink_transitions(offsets,depth,columns,confirmed,ppm)
    return Edge(depth, columns, offsets, confirmed, retained, projection[:,zero] >= .58)
