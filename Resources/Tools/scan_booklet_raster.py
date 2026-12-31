"""Locate the first printed raster rows independently of a scanner shadow."""

import cv2 as cv
import numpy as np


def raster_entries(band, available, zero, ppm, *, verify_exterior=False):
    step = max(1, round(.16 * ppm))
    columns = np.arange(3, band.shape[1] - 3, step)
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    # Use texture along the paper edge. A transition in the normal
    # direction alone may just be the shadow stretching over the backing.
    smooth = cv.GaussianBlur(lab, (max(3, round(.36 * ppm) | 1), 1), max(.8, .078 * ppm))
    rough = np.linalg.norm(lab - smooth, axis=2)
    texture = cv.blur(rough, (max(5, round(.65 * ppm) | 1), max(1, round(.037 * ppm) | 1)))[:, columns]
    y = np.arange(len(texture)) - zero
    exterior = np.mean(texture[(y >= -2.55 * ppm) & (y <= -1.92 * ppm)], axis=0)
    interior = np.median(texture[(y >= .19 * ppm) & (y <= .92 * ppm)], axis=0)
    threshold = np.maximum(3.2, exterior + .33 * (interior - exterior))
    printed = (texture >= threshold) & available[:, columns]
    probes = np.flatnonzero((y >= -1.66 * ppm) & (y <= .27 * ppm))
    after = max(3, round(.23 * ppm))
    before = max(3, round(.28 * ppm))
    transition = np.stack([(printed[row:row+after].mean(axis=0) >= .78)
                           & (printed[row-before:row].mean(axis=0) <= .35) for row in probes])
    first = probes[transition.argmax(axis=0)]
    trusted = transition.any(axis=0) & (interior >= np.maximum(5.2, 2 * exterior + 1.6))
    trusted &= available[:, columns].all(axis=0)
    if verify_exterior:
        # A late transition within the artwork is not the first ink.
        # Inspect the full exterior span, not just the adjacent rows.
        distance = np.arange(len(printed))[:, None]
        flank = (distance >= zero - 2.25*ppm) & (distance < first - .085*ppm)
        rough_outside = np.sum(printed & flank,axis=0) / np.maximum(1,flank.sum(axis=0))
        trusted &= rough_outside <= .055
    return columns, np.where(trusted, y[first], np.nan)


def printed_dot_boundary(band, available, columns, zero, ppm, *, palette=None):
    """Track the press dots from the retained image past a smooth scanner shadow."""
    start = zero-round(2.12*ppm)
    stop = zero+round(.71*ppm)
    if start < 0 or stop > len(band) or stop-start < 22:
        return np.full(len(columns),np.nan)
    sample = band[start:stop]
    light = cv.cvtColor(sample,cv.COLOR_BGR2LAB).astype(np.float32)
    depth = np.arange(start,stop)[:,None]-zero
    valid = available[start:stop,columns]
    outside = (depth[:,0]>=-2.10*ppm) & (depth[:,0]<=-1.42*ppm)
    inside = (depth[:,0]>=.17*ppm) & (depth[:,0]<=.67*ppm)
    exposed_stock = np.median(light[outside][:,columns],axis=0)
    white = ((exposed_stock[:,0]>=228.)
             & (np.linalg.norm(exposed_stock[:,1:]-128.,axis=1)<=7.))
    if palette is not None:
        colours = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.,1:]
        if len(colours):
            separation = np.linalg.norm(exposed_stock[:,None,1:]-colours,axis=2).min(axis=1)
            white |= (separation<=5.) & (exposed_stock[:,0]>=100.)
    radius = max(6,round(.86*ppm))
    window = np.hanning(2*radius+1).astype(np.float32)
    locations = np.arange(-radius,radius+1)
    window *= 41./len(window)
    light -= cv.GaussianBlur(light,(0,0),max(1.,.097*ppm))
    best_ratio = np.zeros(len(columns))
    signal = np.zeros(valid.shape,np.float32)
    quiet = np.zeros(len(columns))
    body = np.zeros(len(columns))
    relative_bins = np.linspace(5.,14.,10)/(2*radius+1)
    for frequency in relative_bins:
        coefficients = np.exp(2j*np.pi*frequency*locations)*window
        real = cv.sepFilter2D(light,-1,coefficients.real.astype(np.float32),np.ones(1,np.float32))[:,columns]
        imaginary = cv.sepFilter2D(light,-1,coefficients.imag.astype(np.float32),np.ones(1,np.float32))[:,columns]
        response = np.sqrt(np.sum(real**2+imaginary**2,axis=2))
        carrier = np.median(response[inside],axis=0)
        floor = np.median(response[outside],axis=0)
        ratio = carrier/np.maximum(floor,2.)
        improve = ratio>best_ratio
        best_ratio[improve],quiet[improve],body[improve] = ratio[improve],floor[improve],carrier[improve]
        signal[:,improve] = response[:,improve]
    threshold = np.maximum(7.,np.maximum(.30*body,2.15*quiet+5.))
    detectable = (signal>=threshold) & valid
    height = max(3,round(.21*ppm)|1)
    stable = cv.boxFilter(detectable.astype(np.float32),-1,(1,height),normalize=True)
    entry = (depth>=-1.56*ppm) & (depth<=.22*ppm) & (stable>=.83)
    index = np.argmax(entry,axis=0)
    before = (np.arange(len(depth))[:,None]<index-max(2,round(.13*ppm))) & (depth>=-1.78*ppm)
    lower = columns-radius
    upper = columns+radius
    registered = ((lower>=0) & (upper<band.shape[1]) & valid.all(axis=0))
    measured = (registered & white & entry.any(axis=0)
                & (np.count_nonzero(before & detectable,axis=0)<=max(1,round(.085*ppm)))
                & (body>=13.) & (body>=2.60*quiet))
    return np.where(measured,depth[index,0],np.nan)


def printed_colour_boundary(band, available, columns, zero, ppm, palette):
    """Find the transition into the retained print through a coloured backing."""
    y = np.arange(len(band))-zero
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    chroma = cv.blur(lab,(max(3,round(.38*ppm)|1),1))[:,columns,1:]
    outside = (y>=-2.35*ppm) & (y<=-1.6*ppm)
    inside = (y>=.27*ppm) & (y<=.83*ppm)
    stock = np.median(chroma[outside],axis=0)
    colours = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.,1:]
    if not len(colours):
        return np.full(len(columns),np.nan)
    calibrated = np.linalg.norm(stock[:,None]-colours,axis=2).min(axis=1)<=5.
    step = np.median(chroma[inside],axis=0)-stock
    separation = np.linalg.norm(step,axis=1)
    projected = np.sum((chroma-stock)*step,axis=2)/np.maximum(separation**2,1.)
    off_colour = np.linalg.norm(chroma-stock-projected[:,:,None]*step,axis=2)
    match = (projected>=.58) & (off_colour<=np.maximum(5.,.35*separation)) & available[:,columns]
    height = max(3,round(.17*ppm)|1)
    coherent = cv.boxFilter(match.astype(np.float32),-1,(1,height),anchor=(0,0))>=.90
    observed = coherent & ((y>=-1.45*ppm) & (y<=.20*ppm))[:,None]
    trusted = (calibrated & (separation>=14.) & observed.any(axis=0)
               & ~match[outside].any(axis=0) & (match[inside].mean(axis=0)>=.82)
               & available[outside|inside][:,columns].all(axis=0))
    return np.where(trusted,y[observed.argmax(axis=0)],np.nan)


def quiet_booklet_corner_margin(band, available, columns, zero, ppm):
    """Check whether the small collar outside a booklet corner contains ink."""
    reach = round(3.5*ppm)
    radius = max(2,round(.085*ppm))
    outer = slice(zero-round(1.20*ppm),zero-round(.50*ppm))
    inner = slice(zero+round(.25*ppm),zero+round(.72*ppm))
    length = band.shape[1]
    result = np.zeros(len(columns),bool)
    for left,right in ((0,min(length,reach+radius)),(max(0,length-reach-radius),length)):
        use = (columns>=left+radius) & (columns<right-radius)
        if not use.any():
            continue
        x = columns[use,None]-left+np.arange(-radius,radius+1)
        lab = cv.cvtColor(band[:,left:right],cv.COLOR_BGR2LAB).astype(np.float32)
        rough = np.linalg.norm(lab-cv.GaussianBlur(lab,(0,0),max(.65,.027*ppm)),axis=2)
        outside = np.quantile(rough[outer][:,x],.90,axis=(0,2))
        inside = np.quantile(rough[inner][:,x],.90,axis=(0,2))
        covered = available[outer.start:inner.stop,left:right][:,x].all(axis=(0,2))
        result[use] = covered & (outside<=2.2) & (inside>=3.) & (outside<=.68*inside)
    return result


def raster_shadow_evidence(band, reading, zero, ppm):
    """Distinguish a clear view of the ink from a shadow on the same white backing."""
    columns, first_ink = reading
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    lab = cv.GaussianBlur(lab,(0,0),max(1.,.15*ppm),sigmaY=.64)[:,columns]
    outside = np.median(lab[zero-round(2.2*ppm):zero-round(1.7*ppm)],axis=0)
    distance = np.arange(len(lab))[:,None]-zero
    leading = (distance>=first_ink-.38*ppm) & (distance<=first_ink-.08*ppm)
    level = np.where(leading,lab[:,:,0],255.).min(axis=0)
    drop = outside[:,0]-level
    white = ((outside[:,0]>=229.) & (np.linalg.norm(outside[:,1:]-128.,axis=1)<6.)
             & np.isfinite(first_ink) & (leading.sum(axis=0)>=2))
    return white & (drop<=10.),white & (drop>=20.)


def merge_booklet_raster(readings, ppm):
    columns = readings[0][0]
    positions = np.stack([row[1] for row in readings])
    clear = np.stack([row[2] for row in readings])
    shadow = np.stack([row[3] for row in readings])
    earliest = np.fmin.reduce(positions)
    latest = np.fmax.reduce(positions)
    combined = np.where(latest-earliest<=.24*ppm,earliest,np.nan)
    direct = np.where(clear,positions,np.nan)
    clean_start = np.fmin.reduce(direct)
    clean_end = np.fmax.reduce(direct)
    # Prefer the independently aligned, unobstructed view only if every
    # competing reading is itself measured in a cast shadow.
    reliable = (clear.any(axis=0) & shadow.any(axis=0) & (clean_end-clean_start<=.17*ppm)
                & ((clear | shadow | ~np.isfinite(positions)).all(axis=0)))
    return columns,np.where(reliable,clean_start,combined)


def taper_to_confirmed_run(knots, room, length, ppm, floor):
    """Follow one measured end of a side while keeping the sound remainder."""
    x = np.arange(length) / (length-1)
    start = knots[:-1] / (length-1)
    stop = (knots[1:]-1) / (length-1)
    # A shallow, continuously joined line. The transition takes several
    # millimetres and cannot turn an uncertain point into a little notch.
    blend = min(.085, 10 * ppm / length)

    def ramp(x, begin):
        delta = np.maximum(0.,x-begin)
        return np.where(delta<blend, .5*delta**2/blend, delta-.5*blend)

    candidates = []
    for reverse in (False,True):
        boundary = 1-start if reverse else stop
        for begin in np.linspace(.22,.72,18):
            factor = ramp(boundary,begin)
            used = factor>0
            if not np.isfinite(room[used]).all() or np.any(room[used] <= floor):
                continue
            slope = min(1.05*ppm, np.min((room[used]-floor) / factor[used]))
            addition = slope*ramp(1-x if reverse else x,begin)
            if np.mean(addition >= .15*ppm) >= .16:
                candidates.append(addition)
    if not candidates:
        return None
    best = max(candidates,key=np.mean)
    return floor+best if np.mean(best) >= .065*ppm else None


def monotone_booklet_edge(knots, room, length, ppm, floor):
    """Follow a supported change across a long stitched edge without local dips."""
    centre = (knots[1:]+knots[:-1]-1)*.5
    valid = np.isfinite(room)
    if valid.mean() < .90 or not valid[[0,-1]].all():
        return None
    ends = np.array_split(room,5)
    increase = np.nanmedian(ends[-1]) >= np.nanmedian(ends[0])
    if not increase:
        room = room[::-1]
        valid = valid[::-1]
        centre = length-1-centre[::-1]
    if np.nanmedian(room[-max(4,len(room)//5):])-np.nanmedian(room[:max(4,len(room)//5)]) < .20*ppm:
        return None
    # A gap may only bridge a small distance between observed sections.
    if np.max(np.diff(centre[valid]),initial=0.) > 10.1*ppm:
        return None
    depths = np.interp(centre,centre[valid],room[valid])
    ceiling = np.maximum(depths,floor)
    rail = np.minimum.accumulate(ceiling[::-1])[::-1]
    # Leave room for the half-width of the smoothing window. The
    # smoothed rail stays inside the measured paper, even near a join.
    shifted = np.maximum(0.,np.arange(length)-2.5*ppm)
    rendered = np.interp(shifted,centre,rail)
    rendered = cv.GaussianBlur(rendered[None],(0,0),max(1.,.90*ppm))[0]
    if np.mean(rendered-floor) < .09*ppm:
        return None
    return rendered if increase else rendered[::-1]


def raster_outline(columns, trace, length, ppm, *, floor=0, allow_taper=True, follow_edge=False):
    # Prefer a single straight cut. A change in the scanned shadow at a
    # join must not create a notch in the paper.
    spacing = max(12, round(4.5 * ppm))
    bins = max(2, round(length / spacing))
    knots = np.linspace(0, length, bins+1).round().astype(int)
    depth = np.full(bins, np.nan)
    for i, (start, stop) in enumerate(zip(knots[:-1], knots[1:])):
        use = (columns >= start) & (columns < stop)
        seen = np.isfinite(trace[use])
        if seen.sum() < max(3, .61 * use.sum()):
            continue
        depth[i] = -np.quantile(trace[use][seen], .77) - .075 * ppm
    taper = None
    if allow_taper and length >= 180 * ppm:
        taper = taper_to_confirmed_run(knots,depth,length,ppm,floor)
    if follow_edge:
        return monotone_booklet_edge(knots,depth,length,ppm,floor)
    observed = np.isfinite(depth)
    bounds = columns[np.isfinite(trace)]
    if (observed.mean() < .96 or len(bounds) == 0 or bounds[0] > .65 * ppm
            or length - 1 - bounds[-1] > .65 * ppm or np.diff(bounds).max(initial=0.) > 2.45 * ppm):
        return taper
    start = knots[:-1][observed] / (length-1) - .5
    stop = (knots[1:][observed]-1) / (length-1) - .5
    # Seek the straight line with the most recovered area whose entire
    # span stays within the measured paper. A shallow slope is only
    # useful when it retains appreciably more source print.
    slopes = np.linspace(-.67 * ppm, .67 * ppm, 35)
    offsets = np.maximum(slopes[:, None]*start, slopes[:, None]*stop)
    limits = np.min(depth[observed] - offsets,axis=1)
    feasible = (limits-abs(slopes)*.5 >= max(floor,.030*ppm)) & (limits >= max(floor+.065*ppm,.10*ppm))
    if not feasible.any():
        return taper
    best = int(np.argmax(np.where(feasible, limits-.08*abs(slopes), -np.inf)))
    mid = len(slopes)//2
    if feasible[mid] and limits[best] - limits[mid] < .082 * ppm:
        best = mid
    straight = limits[best] + slopes[best] * np.linspace(-.5,.5,length)
    if taper is not None and np.mean(taper) >= limits[best]+.08*ppm:
        return taper
    return straight


def raster_band(stitch, matches, existing, depth, ppm):
    extent = int(np.ceil(depth.max()))
    if extent < 2:
        return None
    reach = min(round(.78 * ppm),len(existing))
    excess = stitch.shape[0] - len(existing)
    if excess < extent:
        return None
    band = stitch[excess-extent:excess+reach]
    colour = band[:, :, :3].astype(np.float32)
    rows = np.arange(extent, 0, -1)[:, None]
    alpha = np.clip(depth - rows + 1., 0, 1.)
    use = alpha > 0
    if not matches[excess-extent:excess][use].all() or (band[:extent, :, 3][use] < 250).any():
        return None
    delta = existing[:reach].astype(np.float32) - colour[extent:]
    correction = cv.GaussianBlur(np.median(delta, axis=0)[None], (0, 0), max(1., .5 * ppm))[0]
    error = np.abs(delta - correction)
    # Both sides of the old cut must be the same rendering of the same
    # image. Match the old exposure only in the newly added pixels.
    active = use.any(axis=0)
    if (np.max(abs(correction[active])) > 24 or np.quantile(error[:,active], .95) > 6
            or np.quantile(error[:,active], .995) > 18):
        return None
    rgb = np.uint8(np.rint(np.clip(colour[:extent] + correction, 0, 255)))
    rgb[~use] = 0
    return np.dstack((rgb, np.uint8(np.rint(255. * alpha))))
