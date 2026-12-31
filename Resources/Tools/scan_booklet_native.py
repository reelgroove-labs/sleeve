"""Recover a straight booklet edge directly from registered original scans."""

import cv2 as cv
import numpy as np

def native_donor(samples, view, cuts, outside, ppm, material, raster, paper_edge=None):
    band, covered = samples
    depth = min(band.shape[0] - outside, round(.78 * ppm))
    available = covered[outside:outside+depth].all(axis=0)
    if depth < 4 or not available.any():
        return None

    # Check the pixels at the join to the existing export independently of
    # the feature fit further inside the page. Match exposure only.
    columns = np.arange(view.shape[1])
    rows = np.minimum(cuts+np.arange(depth)[:,None],len(view)-1)
    inner = band[outside:outside+depth].astype(np.float32)
    source = view[rows,columns]
    kernel = (0,0)
    difference = (cv.GaussianBlur(source[:,:,:3].astype(np.float32),kernel,.9)
                  - cv.GaussianBlur(inner,kernel,.9))
    delta = cv.GaussianBlur(np.median(difference, axis=0)[None], (0,0), max(1.,.34*ppm))[0]
    error = np.mean(np.abs(difference-delta),axis=(0,2))
    score = cv.blur(error[None], (max(3,round(.30*ppm)|1),1))[0]
    available &= (np.max(abs(delta),axis=1)<=22.) & (score<=9.) & (error<=21.)
    if source.shape[2] == 4:
        available &= (source[:,:,3] >= 128).all(axis=0)
    columns, trace = raster
    if material is not None:
        _,blank,ink,outline,_ = material
        # A known blank margin can continue the same cut through an area
        # where there is no halftone. Keep a little more room for shadow.
        open_paper = np.isfinite(blank) & np.isfinite(outline) & ~ink
        trace = np.where(~np.isfinite(trace) & open_paper,np.maximum(blank,outline)+.16*ppm,trace)
        # A solid ink band can have a sharp chromatic edge with too little
        # halftone to measure. Follow the hue change only as far as the
        # source already looks like the same retained ink.
        labs = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
        labs = cv.GaussianBlur(labs,(0,0),max(1.,.11*ppm),sigmaY=.65)[:,columns]
        reference = np.median(labs[outside+1:outside+max(3,round(.22*ppm))],axis=0)
        delta_lab = labs-reference
        same = (abs(delta_lab[:,:,0])<=19.) & (np.linalg.norm(delta_lab[:,:,1:],axis=2)<=7.)
        contiguous = np.cumprod(same[:outside+1][::-1],axis=0).sum(axis=0)-1
        stable_body = same[outside:outside+max(3,round(.29*ppm))].mean(axis=0)>=.87
        room = np.maximum(outline+.12*ppm,-contiguous)
        solid = (stable_body & (reference[:,0]<=192.) & (contiguous>=.19*ppm)
                 & np.isfinite(outline) & (room>=outline+.09*ppm) & (room<=-.13*ppm))
        trace = np.where(~np.isfinite(trace) & solid,room,trace)
    if paper_edge is not None:
        # A registered tile can include the paper and a short strip of lid
        # even when the outer part of the sampling band is off the glass.
        # Use the measured transition; the renderer checks coverage again
        # at every pixel it would actually expose.
        direct = np.isfinite(paper_edge)
        candidate = paper_edge + .025*ppm
        # A visible lip or second leaf can end the backing before the
        # first recorded print. Use the inner of those two transitions.
        trace = np.where(direct,np.fmax(candidate,trace),trace)
    trace = np.where(available[columns],trace,np.nan)
    return band[:outside], delta, score, available, columns, trace, covered[:outside], paper_edge


def straight_native_margin(columns, trace, width, ppm):
    seen = np.flatnonzero(np.isfinite(trace))
    if len(seen) < .88*len(columns) or len(seen)<48:
        return None
    places = columns[seen]
    if places[0] > 1.*ppm or width-1-places[-1] > 1.*ppm or np.diff(places).max() > 2.4*ppm:
        return None
    offset = places/(width-1)-.5
    samples = -trace[seen]
    limits = []
    slopes = np.linspace(-.82*ppm,.82*ppm,33)
    for section in np.array_split(np.arange(len(places)),24):
        bounds = samples[section] - slopes[:,None]*offset[section]
        limits.append(np.quantile(bounds,.10,axis=1)-.14*ppm)
    intercepts = np.min(limits,axis=0)
    feasible = intercepts-abs(slopes)*.5 >= max(1.,.045*ppm)
    if not feasible.any():
        return None
    best = int(np.argmax(np.where(feasible,intercepts-.17*abs(slopes),-np.inf)))
    return intercepts[best]+slopes[best]*np.linspace(-.5,.5,width)


def connected_native_margin(columns, trace, width, ppm):
    """Stay on a continuous, supported margin through a short loss of evidence."""
    stations = np.arange(width)
    safe = np.maximum(0.,np.where(np.isfinite(trace),-trace-.14*ppm,0.))
    available = np.interp(stations,columns,safe,left=0.,right=0.).astype(np.float32)
    width_of_blend = max(3,round(1.8*ppm)|1)
    limited = cv.erode(available[None],np.ones((1,width_of_blend),np.uint8))[0]
    # A slow turn into the measured interval avoids creating a new step
    # at a tile handoff or a corner without an exterior scan.
    slope = .031
    limited = np.minimum(np.minimum.accumulate(limited-slope*stations)+slope*stations,
                         np.minimum.accumulate((limited+slope*stations)[::-1])[::-1]-slope*stations)
    limited = np.maximum(0.,limited)
    smoothed = np.convolve(limited,cv.getGaussianKernel(width_of_blend,.30*ppm).ravel(),mode='same')
    return np.minimum(available,smoothed)


def matched_handoffs(candidates, alpha):
    """Keep contiguous runs of the same original scan wherever possible."""
    scores = np.stack([score for _,score in candidates])
    required = alpha.any(axis=0)
    if not np.isfinite(scores.min(axis=0)[required]).all():
        return None
    num,width = scores.shape
    if num == 1:
        return np.zeros(width,np.int8)
    strips = np.stack([cv.GaussianBlur(strip,(0,0),.9) for strip,_ in candidates])
    order = np.arange(num)
    previous = np.zeros((width,num),np.int8)
    selected = np.zeros(width,np.int8)
    padded = np.pad(required.astype(np.int8),1)
    starts = np.flatnonzero(np.diff(padded)==1)
    stops = np.flatnonzero(np.diff(padded)==-1)
    # Compare only the strip the new mask would reveal. The unseen lid
    # and scanner shadows can differ sharply between the two acquisitions.
    difference = abs(strips[:,None]-strips[None,:]).mean(axis=4)
    weights = alpha[np.newaxis,np.newaxis,:,:]
    errors = np.sum(difference*weights,axis=2)/np.maximum(1.,weights.sum(axis=2))
    for start,stop in zip(starts,stops):
        cost = scores[:,start]
        for x in range(start+1,stop):
            joined = (errors[:,:,x-1]<=8.) & (errors[:,:,x]<=8.)
            switching = np.where(joined,29.,np.inf)
            switching[order,order] = 0.
            transitions = cost[:,None]+switching
            previous[x] = transitions.argmin(axis=0)
            cost = transitions[previous[x],order]+scores[:,x]
        selected[stop-1] = cost.argmin()
        if not np.isfinite(cost[selected[stop-1]]):
            return None
        for x in range(stop-1,start,-1):
            selected[x-1] = previous[x,selected[x]]
    return selected


def render_native_extension(view, cuts, donors, ppm):
    """Render a measured straight cut, keeping every existing colour pixel."""
    if not donors:
        return None
    width = view.shape[1]
    columns = donors[0][4]
    near_side = cuts <= 1.35*ppm
    if near_side.mean()<.92:
        return None
    reference = float(np.median(cuts[near_side]))
    relative = np.where(near_side[columns],np.stack([donor[5] for donor in donors]),np.nan)
    traces = relative+cuts[columns]-reference
    trace = np.fmax.reduce(traces)
    # When two TIFFs show different edge positions, the inner edge is the
    # limit. A substantial disagreement needs a better registration.
    contested = abs(trace-np.fmin.reduce(traces)) > .42*ppm
    trace[contested] = np.nan
    has_print = trace <= -.24*ppm
    if len(columns)<2 or np.count_nonzero(has_print)*(columns[1]-columns[0]) < 22.*ppm:
        return None
    outline = straight_native_margin(columns,trace,width,ppm)
    if outline is not None and np.median(outline)>=.10*ppm:
        repaired = render_booklet_margin(view,cuts,donors,traces,reference-outline,near_side,reference,ppm)
        if repaired is not None:
            return repaired
    local_trace = np.fmax.reduce(relative)
    # Never join two visibly different paper boundaries across an overlap.
    local_trace[contested] = np.nan
    target = cuts - connected_native_margin(columns,local_trace,width,ppm)
    repaired = render_booklet_margin(view,cuts,donors,traces,target,near_side,reference,ppm)
    if repaired is not None:
        return repaired
    # If two otherwise usable tiles disagree at the handoff, try the
    # strongest continuous region on a single tile first.
    regions = [(row,cuts-connected_native_margin(columns,offset,width,ppm))
               for row,offset in enumerate(relative)]
    for row,target in sorted(regions,key=lambda item:np.sum(cuts-item[1]),reverse=True):
        repaired = render_booklet_margin(view,cuts,[donors[row]],traces[row:row+1],
                                          target,near_side,reference,ppm)
        if repaired is not None:
            return repaired
    return None


def corroborated_stitched_face(band, available, sources, outside, ppm, *, full_band=False):
    """Use a tile's paper boundary only where the stitch contains that transition."""
    columns = sources[0][4]
    radius = max(2,round(.16*ppm))
    offsets = np.arange(-radius,radius+1)[:,None]
    height = len(band) if full_band else outside
    stitched = cv.GaussianBlur(band[:height].astype(np.float32),(0,0),1.2,sigmaY=.65)
    matched = []
    for pixels,_,_,_,_,_,covered,face in sources:
        if face is None:
            continue
        edge = np.where(np.isfinite(face),face,0).astype(np.int32)+outside
        rows = edge+offsets
        inside = np.isfinite(face) & (rows[0]>=1) & (rows[-1]<height-1)
        rows = np.clip(rows,0,height-1)
        visible = (available[rows,columns] & covered[rows,columns]).all(axis=0)
        tile = cv.GaussianBlur(pixels.astype(np.float32),(0,0),1.2,sigmaY=.65)
        difference = abs(stitched[rows,columns]-tile[rows,columns]).mean(axis=2)
        similar = difference.mean(axis=0)<=9.
        similar &= np.maximum(difference[:radius].mean(axis=0),difference[radius+1:].mean(axis=0))<=11.
        matched.append(np.where(inside & visible & similar,face,np.nan))
    if not matched:
        return None
    face = np.fmax.reduce(matched)
    return face if full_band or np.mean(np.isfinite(face))>=.88 else None


def render_stitched_booklet_extension(view, cuts, sources, sample, outside, ppm, *, matched_face=False):
    """Prefer one straight cut when the original tiles bound the assembled strip."""
    if not sources or sample is None:
        return None
    columns = sources[0][4]
    reference = float(np.median(cuts))
    readings = np.stack([source[5] for source in sources])
    # Keep the more inward edge in an overlap. The assembled strip has
    # already blended the source exposures at this position.
    trace = np.fmax.reduce(readings)
    band,available = sample
    if band.shape[2]==4:
        available = available & (band[:,:,3]>=250)
    if matched_face:
        face = corroborated_stitched_face(band[:,:,:3],available,sources,outside,ppm)
        if face is None:
            return None
        trace = np.where(np.isfinite(face),face+.025*ppm,trace)
    measured = trace+cuts[columns]-reference
    outline = straight_native_margin(columns,measured,view.shape[1],ppm)
    if outline is not None and np.median(outline)>=.10*ppm:
        donor = native_donor((band[:,:,:3],available),view,cuts,outside,ppm,None,(columns,trace))
        if donor is not None:
            repaired = render_booklet_margin(view,cuts,[donor],measured[None],reference-outline,
                                              cuts<=1.35*ppm,reference,ppm)
            if repaired is not None:
                return repaired
    if matched_face:
        return None
    physical = [source[7] for source in sources if source[7] is not None]
    if not physical:
        return None
    paper = np.fmax.reduce(physical)
    return restore_blank_booklet_margin(view,cuts,band[:,:,:3],available,columns,paper,outside,ppm)


def render_booklet_raster_rail(view, cuts, sample, raster, paper, outside, ppm):
    """Keep a single straight strip when the TIFFs independently trace its print."""
    if sample is None or raster is None:
        return None
    columns, printed = raster
    trace = printed.copy()
    if paper is not None and np.array_equal(columns,paper[0]):
        # A later physical edge is a hard limit. An earlier optical edge
        # can be a shadow and cannot override the start of the actual raster.
        trace = np.where(np.isfinite(trace),np.fmax(trace,paper[1]),np.nan)
    near_side = cuts <= 1.35*ppm
    if near_side.mean()<.98 or np.mean(trace<-.42*ppm)<.78:
        return None
    reference = float(np.median(cuts))
    measured = trace+cuts[columns]-reference
    outline = straight_native_margin(columns,measured,view.shape[1],ppm)
    if outline is None or np.median(outline)<.18*ppm:
        return None
    band, visible = sample
    if band.shape[2]==4:
        visible = visible & (band[:,:,3]>=250)
    donor = native_donor((band[:,:,:3],visible),view,cuts,outside,ppm,None,(columns,trace))
    if donor is None:
        return None
    return render_booklet_margin(view,cuts,[donor],measured[None],reference-outline,near_side,reference,ppm)


def white_booklet_overlap(donors, columns, ppm):
    """Require agreement in an overlap between independently matched white-lid scans."""
    traces = []
    for band,_,_,_,stations,trace,covered,_ in donors:
        if not np.array_equal(stations,columns):
            continue
        edge = slice(round(.12*ppm),round(.57*ppm))
        stock = band[edge][:,columns]
        visible = covered[edge][:,columns].all(axis=0)
        white = visible & (np.median(stock.min(axis=2),axis=0)>=220.)
        white &= np.median(np.ptp(stock,axis=2),axis=0)<=10.
        if np.count_nonzero(white & np.isfinite(trace))>=.20*len(columns):
            traces.append(np.where(white,trace,np.nan))
    step = max(1.,float(np.median(np.diff(columns))))
    for index,first in enumerate(traces):
        for second in traces[index+1:]:
            agrees = np.isfinite(first) & np.isfinite(second) & (abs(first-second)<=.42*ppm)
            if np.count_nonzero(agrees)*step>=15.*ppm:
                return True
    return False


def white_booklet_rail(columns, trace, width, ppm):
    """Fit a single cut inside the printed raster measured across the page."""
    x = columns/(width-1)
    observed = np.isfinite(trace)
    if observed.mean()<.93:
        return None
    places = columns[observed]
    if max(places[0],width-1-places[-1])>.65*ppm or np.diff(places).max(initial=0)>1.4*ppm:
        return None
    lead = (x>=.025) & (x<=.20)
    trail = (x>=.80) & (x<=.975)
    if any(np.count_nonzero(region & observed)<.76*region.sum() for region in (lead,trail)):
        return None
    anchors = [lead & observed,trail & observed]
    points = [np.median(x[region]) for region in anchors]
    faces = [np.median(trace[region]) for region in anchors]
    # Keep a quarter millimetre inside the observed press dots. The final
    # crop still has to pass a new check against the original scans.
    slope = (faces[1]-faces[0])/(points[1]-points[0])
    endpoints = np.rint(faces[0]+slope*(np.arange(2)-points[0])+.25*ppm)
    if endpoints.min()<-.91*ppm or endpoints.max()>-.15*ppm or abs(slope)>.60*ppm:
        return None
    difference = np.interp(x,[0.,1.],endpoints)-trace
    comparisons = np.array_split(np.flatnonzero(observed),24)
    if any(np.mean(difference[cell]<-.09*ppm)>.12 for cell in comparisons):
        return None
    return np.linspace(*endpoints,width)


def render_white_overlap_rail(view, cuts, sample, sources, raster, outside, ppm):
    """Restore a straight strip without using the white optical edge as the cut."""
    if sample is None or raster is None or view.shape[2]!=3 or np.any(cuts):
        return None
    columns,trace = raster
    if len(columns)<48 or not white_booklet_overlap(sources,columns,ppm):
        return None
    line = white_booklet_rail(columns,trace,len(cuts),ppm)
    if line is None:
        return None
    band,visible = sample
    if band.shape[2]==4:
        visible = visible & (band[:,:,3]>=250)
    band = band[:,:,:3]
    donor = native_donor((band,visible),view,cuts,outside,ppm,None,raster)
    if donor is None or not donor[3].all():
        return None
    pad = -int(line.min())
    alpha = np.rint(255*np.clip(np.arange(-pad,0)[:,None]-line+.75,0.,1.)).astype(np.uint8)
    if not visible[outside-pad:outside][alpha>0].all():
        return None
    expanded = np.empty((len(view)+pad,len(cuts),4),np.uint8)
    expanded[pad:] = cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    colours = band[outside-pad:outside].astype(np.float32)+donor[1]
    expanded[:pad,:,:3] = np.rint(np.clip(colours,0.,255.)).astype(np.uint8)
    expanded[:pad,:,3] = alpha
    return expanded,pad


def lit_booklet_tail_rail(columns, face, lit, width, ppm):
    """Widen towards a visible corner while preserving the unmeasured end."""
    measured = lit & np.isfinite(face) & (face<-.12*ppm)
    if np.count_nonzero(measured)<.30*len(columns):
        return None
    places = columns[measured]
    limits = -face[measured]
    if (width-1-places[-1]>.40*ppm or np.diff(places).max(initial=0)>1.05*ppm
            or np.any((np.diff(places)>.22*ppm) & (abs(np.diff(limits))>.16*ppm))):
        return None
    distance = places[1:]-places[0]
    slope = min(np.min((limits[1:]-.018*ppm)/distance),.19*ppm/(width-1-places[0]))
    extent = np.maximum(0.,np.arange(width)-places[0])*slope
    if extent[-1]<.09*ppm or np.count_nonzero(extent>=.07*ppm)<16.*ppm:
        return None
    return extent


def render_lit_booklet_tail(view, shaded, bright, outside, columns, ppm):
    """Use only paper recorded inside the clear coloured-backing transition."""
    from scan_booklet_shadow import overlap_registration

    shade,shade_covered,outer,_,in_shadow = shaded
    light,light_covered,face,lit,_ = bright
    depth = round(2.4*ppm)
    compatible = lit & in_shadow & np.isfinite(outer) & (abs(outer-face)<=1.2*ppm)
    positions = np.arange(view.shape[1])
    overlap = np.interp(positions,columns,compatible,left=0,right=0)>=.99
    overlap &= (shade_covered[outside:outside+depth] & light_covered[outside:outside+depth]).all(axis=0)
    if np.count_nonzero(overlap)<18.*ppm:
        return None
    placement = overlap_registration(shade[outside:outside+depth],light[outside:outside+depth],overlap,ppm)
    if placement is None:
        return None
    extent = lit_booklet_tail_rail(columns,face,lit,len(positions),ppm)
    if extent is None:
        return None
    pad = int(np.ceil(extent[-1]))
    alpha = np.rint(255*np.clip(np.arange(-pad,0)[:,None]+extent+.75,0.,1.)).astype(np.uint8)
    donor = native_donor((light,light_covered),view,np.zeros(len(positions),np.int32),outside,ppm,
                         None,(columns,face))
    added = alpha>0
    if donor is None or not donor[3][added.any(axis=0)].all():
        return None
    if not light_covered[outside-pad:outside][added].all():
        return None
    expanded = np.empty((len(view)+pad,len(positions),4),np.uint8)
    expanded[pad:] = cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    colours = light[outside-pad:outside].astype(np.float32)+donor[1]
    expanded[:pad,:,:3] = np.rint(np.clip(colours,0.,255.)).astype(np.uint8)
    expanded[:pad,:,3] = alpha
    return expanded,pad


def render_booklet_confirmed_line(view, cuts, sample, boundary, outside, ppm):
    """Keep a single straight cut within a continuously measured source boundary."""
    if sample is None or boundary is None:
        return None
    columns, edge = boundary
    if np.isfinite(edge).mean()<.90:
        return None
    near_side = cuts <= 1.35*ppm
    if near_side.mean()<.98:
        return None
    reference = float(np.median(cuts))
    measured = edge+cuts[columns]-reference
    outline = straight_native_margin(columns,measured,view.shape[1],ppm)
    if outline is None or np.median(outline)<.11*ppm:
        return None
    band, visible = sample
    if band.shape[2]==4:
        visible = visible & (band[:,:,3]>=250)
    donor = native_donor((band[:,:,:3],visible),view,cuts,outside,ppm,None,boundary)
    if donor is None:
        return None
    return render_booklet_margin(view,cuts,[donor],measured[None],reference-outline,near_side,reference,ppm,
                                 confirm_colour_gaps=True)


def render_registered_booklet_line(view, cuts, sample, boundary, outside, ppm):
    """Restore a straight strip inside a measured coloured backing transition."""
    if sample is None or boundary is None:
        return None
    columns, edge = boundary
    near_side = cuts <= round(.15*ppm)
    if near_side.mean()<.985 or not np.isfinite(edge).any():
        return None
    reference = float(np.median(cuts[near_side]))
    outline = straight_native_margin(columns,edge+cuts[columns]-reference,len(cuts),ppm)
    if outline is None or np.median(outline)<.11*ppm:
        return None
    # This route restores an outer strip. Leave an existing inset corner
    # untouched so a clipped corner cannot gain a sliver of scan backing.
    target = np.rint(reference-outline).astype(int)
    pad = -int(target.min())
    if not 0<pad<=round(.44*ppm) or np.any(target>=0):
        return None
    band, visible = sample
    if band.shape[2]==4:
        visible = visible & (band[:,:,3]>=250)
    donor = native_donor((band[:,:,:3],visible),view,cuts,outside,ppm,None,boundary)
    if donor is None:
        return None
    if view.shape[2]==4:
        near_side &= view[0,:,3]>=128
    if np.any(near_side & ~donor[3]) or np.any(cuts[near_side]!=0):
        return None
    rows = np.arange(-pad,0)[:,None]
    exposed = (rows>=target) & near_side
    if np.any(exposed & ~visible[outside-pad:outside]):
        return None
    restored = np.zeros((len(view)+pad,len(cuts),4),np.uint8)
    restored[pad:] = view if view.shape[2]==4 else cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    # Apply the same local exposure as at the join to the existing export.
    colours = np.rint(np.clip(band[outside-pad:outside,:,:3]+donor[1],0,255)).astype(np.uint8)
    restored[:pad,:,:3][exposed] = colours[exposed]
    restored[:pad,:,3][exposed] = 255
    return restored,pad


def refine_registered_booklet_line(view, cuts, sample, boundary, palette, outside, ppm):
    """Finish a partial recovery with one source-supported straight edge."""
    if sample is None or boundary is None:
        return None
    columns, edge = boundary
    absolute = edge + cuts[columns]
    known = np.isfinite(absolute)
    if known.mean()<.94 or cuts.max()>1.3*ppm:
        return None
    x = np.linspace(-.5,.5,len(cuts))
    slopes = np.linspace(-1.3*ppm,1.3*ppm,53)
    locations = np.flatnonzero(known)
    if np.diff(columns[locations]).max(initial=0)>1.65*ppm:
        return None
    limits = []
    for cell in np.array_split(np.arange(len(columns)),24):
        support = cell[known[cell]]
        if len(support)<.70*len(cell):
            return None
        depths = absolute[support]-slopes[:,None]*x[columns[support]]
        limits.append(np.quantile(depths,.90,axis=1))
    offsets = np.max(limits,axis=0)+.10*ppm
    choice = int(np.argmin(offsets+.018*abs(slopes)))
    line = offsets[choice]+slopes[choice]*x
    if np.quantile(cuts-line,.50)<.13*ppm or np.any(line>cuts+1.):
        return None

    band, visible = sample
    if band.shape[2]==4:
        visible = visible & (band[:,:,3]>=250)
    donor = native_donor((band[:,:,:3],visible),view,cuts,outside,ppm,None,boundary)
    if donor is None:
        return None
    start = min(0,int(np.floor(line.min())))
    rows = np.arange(start,int(cuts.max())+1)[:,None]
    alpha = np.rint(255.*np.clip(rows-line+.5,0.,1.)).astype(np.uint8)
    wanted = (alpha>0) & (rows<cuts)
    source_rows = outside+rows-cuts
    px = np.arange(len(cuts))
    sampled = np.clip(source_rows,0,len(band)-1)
    covered = donor[3] & visible[sampled,px] & (source_rows>=0) & (source_rows<len(band))
    if not covered[wanted].all():
        return None
    colours = np.rint(np.clip(band[sampled,px,:3]+donor[1],0.,255.)).astype(np.uint8)
    output = np.zeros((len(view)-start,len(cuts),4),np.uint8)
    output[-start:] = view if view.shape[2]==4 else cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    strip = output[:len(rows)]
    fresh = wanted & (strip[:,:,3]==0)
    # At a corner the straight side can extend into the scanner sheet.
    # Keep the calibrated colour out of the new pixels at the two ends.
    tint = palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.,1:]
    corner = min(len(cuts)//2,round(1.1*ppm))
    if len(tint) and corner:
        for tip in (slice(0,corner),slice(-corner,None)):
            lab = cv.cvtColor(colours[:,tip],cv.COLOR_BGR2LAB).astype(np.float32)
            distance = np.linalg.norm(lab[:,:,None,1:]-tint,axis=-1).min(axis=2)
            remove = fresh[:,tip] & (distance<=5.2)
            alpha[:,tip][remove] = 0
    strip[:,:,:3][fresh] = colours[fresh]
    np.maximum(strip[:,:,3],alpha,out=strip[:,:,3],where=wanted)
    return output,-start


def limit_white_booklet_extension(view, cuts, restored, pad, ppm):
    """Keep a newly exposed scanner shadow out of an otherwise white margin."""
    columns = np.arange(view.shape[1])
    rows = cuts+np.arange(round(.69*ppm)+1)[:,None]
    if rows.max() >= len(view):
        return restored,pad
    old_edge = view[rows,columns,:3].astype(np.float32)
    white = ((np.quantile(old_edge.min(axis=2),.12,axis=0)>=228.)
             & (np.quantile(np.ptp(old_edge,axis=2),.90,axis=0)<=9.))
    if white.mean()<.985:
        return restored,pad
    depth = min(round(2.55*ppm),int(cuts.min())+pad)
    if depth<2:
        return restored,pad
    edge = pad+cuts
    rows = edge+np.arange(-depth,0)[:,None]
    strip = restored[rows,columns]
    reference = np.median(old_edge[max(1,round(.20*ppm)):],axis=(0,2))
    darkness = np.where(strip[:,:,3]>=192,reference-strip[:,:,:3].mean(axis=2),0.)
    width = max(3,round(.38*ppm)|1)
    exposure = cv.blur(np.maximum.accumulate(darkness[::-1],axis=0),(width,1))
    shade = (exposure>=15.) & white
    unacceptable = (cv.blur(shade.astype(np.float32),(max(3,round(.75*ppm)|1),1))>=.90).any(axis=1)
    if not unacceptable.any():
        return restored,pad
    safe_depth = int(unacceptable.argmax())
    if safe_depth<max(2,round(.11*ppm)):
        return None
    # Apply one continuous line beside the established cut. Only opacity
    # in the extension changes and the actual scan texture is preserved.
    limit = edge-safe_depth
    clipped = restored.copy()
    extent = int(limit.max())
    clipped[:extent,:,3] = np.where(np.arange(extent)[:,None]<limit,0,clipped[:extent,:,3])
    skipped = min(pad,int(limit.min()))
    return clipped[skipped:],pad-skipped


def straight_booklet_trim(view, boundary, ppm):
    """Remove a measured backing or lower-page strip with one straight line."""
    columns, depth = boundary
    valid = np.isfinite(depth)
    if valid.mean()<.88 or np.count_nonzero(depth>.075*ppm)<10.*ppm/max(1,np.median(np.diff(columns))):
        return None
    if view.shape[2]==4:
        cut = (view[:,:,3]>=128).argmax(axis=0)
    else:
        cut = np.zeros(view.shape[1],np.int32)
    x = columns/(view.shape[1]-1)-.5
    edge = depth+cut[columns]
    slopes = np.linspace(-.75*ppm,.75*ppm,31)
    cells = np.array_split(np.arange(len(columns)),max(10,round(view.shape[1]/(12.*ppm))))
    limits = []
    for cell in cells:
        selected = cell[valid[cell]]
        if len(selected)<.57*len(cell):
            return None
        residual = edge[selected]-slopes[:,None]*x[selected]
        limits.append(np.quantile(residual,[.08,.91],axis=1))
    bounds = np.stack(limits)
    intercept = np.max(bounds[:,1],axis=0)+.025*ppm
    deepest = np.min(bounds[:,0],axis=0)+.49*ppm
    feasible = intercept<=deepest
    if not feasible.any():
        return None
    index = np.argmin(np.where(feasible,intercept+.045*abs(slopes),np.inf))
    target = intercept[index]+slopes[index]*np.linspace(-.5,.5,view.shape[1])
    compare = target[columns]-edge
    if np.count_nonzero(valid & ((compare<-.055*ppm) | (compare>.56*ppm)))>.025*valid.sum():
        return None
    if np.count_nonzero(target-cut>=.07*ppm)<18.*ppm:
        return None
    result = view.copy() if view.shape[2]==4 else cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    # Keep the existing transparency and the original RGB, including the
    # corners. The straight mask only affects the newly excluded strip.
    reach = min(len(view),int(np.ceil(target.max()))+2)
    alpha = np.rint(255.*np.clip(np.arange(reach)[:,None]-target+.75,0.,1.)).astype(np.uint8)
    np.minimum(result[:reach,:,3],alpha,out=result[:reach,:,3])
    return result


def restore_blank_booklet_margin(view, cuts, band, available, columns, paper, outside, ppm):
    """Keep more of an independently observed pale sheet with a straight cut."""
    marked = np.isfinite(paper) & (paper<-.46*ppm)
    if np.mean(marked)<.68 or np.max(cuts)>1.12*ppm:
        return None
    lab = cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    smooth = cv.GaussianBlur(lab,(0,0),max(1.,.11*ppm),sigmaY=.70)
    inner = smooth[outside+max(2,round(.20*ppm)):outside+max(5,round(.70*ppm))]
    tone = np.median(inner,axis=0)
    relative = smooth-tone
    stock_chroma = np.linalg.norm(tone[:,1:]-128.,axis=1)
    difference = np.linalg.norm(relative[:,:,1:],axis=2)
    detail = np.linalg.norm(lab-smooth,axis=2)
    paper_limit = cuts[columns][marked]+paper[marked]+.13*ppm
    reference = float(np.median(cuts))
    # Also recognise a uniformly pale sheet photographed under mild shade.
    # The expanded pixels must match the adjacent paper tone at every column.
    for stock_level, strip_level, light_difference, native_detail in ((229.,226.,16.,10.),(222.,198.,24.,12.)):
        if not ((tone[:,0]>=stock_level) & (stock_chroma<=5.2)).all():
            continue
        same = (smooth[:,:,0]>=strip_level) & (abs(relative[:,:,0])<=light_difference) & (difference<=7.)
        same &= (detail<=native_detail) & available
        reach = np.cumprod(same[:outside][::-1],axis=0).sum(axis=0)
        cut = max(np.max(cuts-reach)+.07*ppm,np.max(paper_limit))
        if np.median(cuts-cut)<.24*ppm:
            continue
        trace = -reach[columns].astype(float)
        donor = native_donor((band,available),view,cuts,outside,ppm,None,(columns,trace))
        if donor is None:
            continue
        target = np.full(view.shape[1],cut,np.float32)
        measured = trace+cuts[columns]-reference
        result = render_booklet_margin(view,cuts,[donor],measured[None],target,cuts<=1.35*ppm,reference,ppm)
        if result is not None:
            return result
    return None


def render_booklet_margin(view, cuts, donors, traces, target, near_side, reference, ppm, *, confirm_colour_gaps=False):
    width = view.shape[1]
    columns = donors[0][4]
    start = min(0,int(np.floor(target.min())))
    fringe = max(2,round(.13*ppm))
    stop = min(len(view),int(cuts[near_side].max())+fringe)
    if stop-start > round(2.55*ppm):
        return None
    rows = np.arange(start,stop)[:,None]
    active = (cuts-target >= .5) & near_side
    alpha = np.clip(rows-target+1.,0,1.) * (rows<cuts) * active
    needs_pixels = alpha.any(axis=0)
    if np.count_nonzero((cuts-target) >= .10 * ppm) < 14.*ppm:
        return None
    reachable = np.isfinite(traces) & (traces <= target[columns]-reference+.035*ppm)

    # Choose the donor with the closest matching inner pixels. A hole in
    # source coverage never gets filled with a synthetic pixel.
    candidates = []
    for donor,possible in zip(donors,reachable):
        band,delta,score,valid,_,_,coverage,_ = donor
        # A long run where the detector has no backing-to-ink transition
        # cannot support this proposal. Intermediate columns only inherit
        # the evidence of their two neighbours.
        stations = columns[possible]
        if not len(stations):
            continue
        pos = np.arange(width)
        hi = np.searchsorted(stations,pos)
        low = stations[np.maximum(0,hi-1)]
        high = stations[np.minimum(len(stations)-1,hi)]
        depth_support = (abs(low-pos)<=1.05*ppm) & (abs(high-pos)<=1.05*ppm)
        source_rows = len(band)+rows-cuts
        indices = np.clip(source_rows,0,len(band)-1)
        has_source = (source_rows>=0) & (source_rows<len(band)) & coverage[indices,pos]
        covered = np.where(alpha>0,has_source,True).all(axis=0)
        pixels = band[indices,pos]
        corrected = np.clip(pixels.astype(np.float32)+delta,0,255)
        if confirm_colour_gaps:
            gap = (~depth_support & needs_pixels & (stations[0]<=pos) & (pos<=stations[-1])
                   & (high-low<=1.85*ppm))
            if gap.any():
                # Check the added pixels themselves. An uncertain scan join
                # cannot extend the cut into a different colour or a shadow.
                body_rows = np.minimum(cuts+np.arange(max(3,round(.20*ppm)))[:,None],len(view)-1)
                body = np.median(view[body_rows,pos,:3],axis=0).astype(np.float32)
                window = max(3,round(.22*ppm)|1)
                current = cv.blur(body[None],(window,1))[0]
                restored = cv.blur(corrected,(window,1))
                colour_error = np.linalg.norm(restored-current,axis=2)
                compatible = np.where(alpha>0,colour_error<=17.,True).all(axis=0)
                depth_support |= gap & compatible
        candidates.append((corrected,np.where(valid & covered & depth_support,score,np.inf)))
    if not candidates:
        return None
    best = matched_handoffs(candidates,alpha)
    if best is None:
        return None
    colours = np.zeros((len(rows),width,3),np.float32)
    for index,(strip,_) in enumerate(candidates):
        use = (best == index) & needs_pixels
        colours[:,use] = strip[:,use]
    if view.shape[2] == 3:
        view = cv.cvtColor(view,cv.COLOR_BGR2BGRA)
    restored = np.zeros((len(view)-start,width,4),np.uint8)
    restored[-start:] = view
    patch = restored[:len(rows)]
    use = (alpha>0) & (patch[:,:,3]==0)
    patch[:,:,:3][use] = np.rint(colours[use]).astype(np.uint8)
    patch[:,:,3][use] = np.rint(255*alpha[use]).astype(np.uint8)
    # The old cut's antialiasing now lies inside the measured paper. An
    # old partially transparent row must not leave a grey internal line.
    inner_fringe = (rows>=cuts-fringe) & (rows<cuts+fringe) & needs_pixels
    inside_alpha = np.rint(255*np.clip(rows-target+1.,0,1.)).astype(np.uint8)
    continuous = inner_fringe & (patch[:,:,3]>0)
    np.maximum(patch[:,:,3],inside_alpha,out=patch[:,:,3],where=continuous)
    opacity = patch[:,:,3]
    already_inside = np.maximum.accumulate(opacity,axis=0)>=128
    if np.any(inner_fringe & already_inside & (opacity<128)):
        return None
    if np.count_nonzero(use) < .08*ppm*max(14.*ppm,needs_pixels.sum()):
        return None
    return restored,-start
