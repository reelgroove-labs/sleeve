"""Check whether a broad area of bare rim is caused by an off-centre cut."""
from pathlib import Path

import cv2 as cv
import numpy as np

from cd_uitsnijden import fit_label_circle, output_disc_circle
from scan_paper_border_review import save
from scan_paper_registration import register_paper


def polar(image, center, radius, depths, unit, inverse=None):
    points = np.float32(center+(radius+depths[:,None,None])*unit)
    if inverse is not None:
        points=cv.perspectiveTransform(points.reshape(1,-1,2),inverse).reshape(points.shape)
    return cv.remap(image,points[:,:,0],points[:,:,1],cv.INTER_CUBIC)


def printed_circle(raw, matrix, seed, ppm, unit):
    center,radius=seed[:2],seed[2]
    offsets=np.arange(-round(2.2*ppm),round(1.7*ppm)+1)
    lab=cv.cvtColor(polar(raw,center,radius,offsets,unit,np.linalg.inv(matrix)),cv.COLOR_BGR2LAB)
    lab=cv.GaussianBlur(lab.astype('float32'),(5,3),.95)
    chroma=np.linalg.norm(lab[:,:,1:]-128,axis=2)
    width=max(2,round(.13*ppm))
    rows=np.arange(2*width,len(offsets)-6*width)
    ink,rim=chroma[rows-width],chroma[rows+width]
    contrast=ink-rim
    # A glossy rim has low chroma beyond the single strong transition.
    # A border drawn on the label lacks that sustained neutral ring.
    supported=(ink>28)&(rim<26)&(contrast>14)
    for window in (2,3,4,5):
        supported &= chroma[rows+window*width]<26
    rays=np.arange(len(unit))
    best=np.argmax(np.where(supported,contrast,-1),axis=0)
    valid=supported[best,rays]
    if valid.mean()<.78 or min(section.mean() for section in np.array_split(valid,8))<.54:
        return None
    points=center+(radius+offsets[rows[best],None])*unit
    try:
        fit=fit_label_circle(points[valid],center,radius)
    except ValueError:
        return None
    residual=np.abs(np.linalg.norm(points-fit[:2],axis=1)-fit[2])
    measured=valid & (residual <= .17*ppm)
    if (measured.mean()<.74 or min(s.mean() for s in np.array_split(measured,8))<.52
            or np.quantile(residual[valid],.90)>.16*ppm
            or not 56.7*ppm <= fit[2] <= 60.1*ppm):
        return None
    return fit,measured,residual


def arc_seed(image, ppm):
    """Recover a starting circle for measurement only, never for final approval.

    A local rim trim only subtracts alpha. Untrimmed arcs still identify the
    original circle, even if the mask no longer passes output_disc_circle.
    """
    contours,_=cv.findContours(np.uint8(image[:,:,3]>=128),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour=max(contours,key=cv.contourArea)
    (cx,cy),radius=cv.minEnclosingCircle(contour)
    if not 54*ppm<=radius<=62*ppm:
        return None
    delta=contour[:,0].astype(float)-(cx,cy)
    inset=radius-np.linalg.norm(delta,axis=1)
    if np.max(inset)>.55*ppm+2 or np.median(inset)>1.75:
        return None
    return np.array([cx,cy,radius])


def ink_profile(raw, matrix, fit, ppm, unit):
    """Locate the sustained ink-to-metal crossing near the fitted circle.

    Use the local print colour, so a change of hue or a white stripe is not
    interpreted as a dent. Only interpolate short gaps between supported arcs.
    """
    width=max(5,round(.42*ppm))
    offsets=np.arange(-width,width+1)
    colour=polar(raw,fit[:2],fit[2],offsets,unit,np.linalg.inv(matrix)).astype(np.float32)
    colour-=colour.mean(axis=2,keepdims=True)
    band=width//2
    ink=np.median(colour[:band],axis=0)
    bare=np.median(colour[-band:],axis=0)
    diff=ink-bare
    mag=(diff*diff).sum(axis=1)
    strength=((colour-bare)*diff).sum(axis=2)/np.maximum(mag,1.)
    strength=cv.GaussianBlur(strength,(1,5),.8)
    # Slightly favour the ink side of the optical transition.
    level=.6
    crossing=(strength[:-1]>=level)&(strength[1:]<level)
    idx=crossing.argmax(axis=0)
    a=np.arange(len(unit))
    v=strength[idx,a]
    depth=offsets[idx]+(v-level)/np.maximum(.001,v-strength[idx+1,a])
    ok=(np.linalg.norm(ink,axis=1)>40)&(mag>30**2)&(crossing.sum(axis=0)==1)&(abs(depth)<.20*ppm)
    # Validate fixed angles, not slices of the compressed list of hits.
    if (ok.mean()<.80 or min(v.mean() for v in np.split(ok,36))<.5
            or np.diff(np.r_[a[ok],a[ok][0]+len(a)]).max()>len(a)/60):
        return None
    smooth=np.interp(a,a[ok],depth[ok],period=len(a))
    smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(smooth,5,mode='wrap'),11),axis=1)
    smooth=cv.GaussianBlur(np.pad(smooth,18,mode='wrap')[None,:],(37,1),6)[0,18:-18]
    # Keep subpixel alpha inside the optically mixed edge, by at most
    # three quarters of one pixel. Never erode the whole image.
    return smooth-min(.75,.03*ppm),depth,ok


def render_bounds(fit, ppm, profile):
    radius=fit[2]+(.025*ppm if profile is None else np.max(profile))
    start=np.floor(fit[:2]-radius-1).astype(int)
    end=np.ceil(fit[:2]+radius+1).astype(int)
    if profile is not None:
        end=start+int(max(end-start))
    return start,end


def render(image, raw, transform, fit, ppm, profile=None):
    cx,cy,radius=fit
    (xmin,ymin),(xmax,ymax)=render_bounds(fit,ppm,profile)
    width,height=xmax-xmin+1,ymax-ymin+1
    crop=image[max(0,ymin):ymax+1,max(0,xmin):xmax+1]
    placed=np.zeros((height,width,4),np.uint8)
    ix,iy=max(0,-xmin),max(0,-ymin)
    placed[iy:iy+crop.shape[0],ix:ix+crop.shape[1]]=crop
    yy,xx=np.ogrid[np.float32(ymin):np.float32(ymax+1),np.float32(xmin):np.float32(xmax+1)]
    distance=np.hypot(xx-cx,yy-cy)
    alpha=placed[:,:,3]
    if profile is None:
        radius+=.025*ppm
    outer=distance>=radius-2.6*ppm
    coverage=radius+.5-distance
    if profile is not None:
        y,x=np.nonzero(abs(coverage)<np.max(abs(profile))+1)
        angle=np.arctan2(y+ymin-cy,x+xmin-cx)
        coverage[y,x]+=np.interp(angle,np.arange(len(profile))*2*np.pi/len(profile),profile,period=2*np.pi)
    outline=np.uint8(np.rint(255*np.clip(coverage,0,1)))
    restore=outer & (outline>alpha)
    if restore.any():
        y,x=np.nonzero(restore)
        coordinates=np.column_stack((x+xmin,y+ymin)).astype('float32')
        xy=cv.perspectiveTransform(coordinates[None],np.linalg.inv(transform))[0]
        if np.any(xy<2) or np.any(xy>=np.array(raw.shape[1::-1])-2):
            return None
        aligned=cv.warpPerspective(raw,np.float64([[1,0,-xmin],[0,1,-ymin],[0,0,1]])@transform,
                                   (width,height),flags=cv.INTER_CUBIC)
        placed[y,x,:3]=aligned[y,x]
    alpha[outer]=outline[outer]
    return placed


def rim_offsets(alpha, offsets):
    """Locate the half-opacity boundary on each outward ray, in source pixels."""
    # The outermost opaque pixel centre lies inside the real edge. Using its
    # fitted radius to check an antialiased trim biases small discs inwards.
    inside=alpha>=128
    if not inside[0].all() or inside[-1].any() or (inside[1:] & ~inside[:-1]).any():
        return None
    last=inside.sum(axis=0)-1
    rays=np.arange(alpha.shape[1])
    inner=alpha[last,rays].astype(float)
    outer=alpha[last+1,rays].astype(float)
    fraction=(inner-127.5)/(inner-outer)
    return offsets[last]+fraction*(offsets[last+1]-offsets[last])


def repair_printed_disc(path, source, dpi, *, rim_trim_px=0):
    """Use a separately proven round boundary, preserving the original hub and text."""
    if not dpi or not 300<=dpi<=1200:
        return None
    path=Path(path)
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None:
        raise OSError('Could not read the saved CD image')
    if image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8:
        return None
    ppm=dpi/25.4
    circle=output_disc_circle(image,dpi)
    uneven=circle is None
    if uneven and not rim_trim_px:
        return None
    # A short arc trim may pass the global roundness test. Fit from the
    # surviving arcs in either case so raster rounding cannot choose the cut.
    if rim_trim_px:
        seed_from_arcs=arc_seed(image,ppm)
        if seed_from_arcs is not None:
            circle=seed_from_arcs
        elif uneven:
            return dict(status='unmeasured',reason='The trimmed CD outline is not reliably circular.')
    seed=np.asarray(circle)
    theta=np.arange(720)*2*np.pi/720
    unit=np.column_stack((np.cos(theta),np.sin(theta)))
    edge=polar(image[:,:,:3],seed[:2],seed[2],-np.rint(ppm*np.linspace(1.45,1.9,5)),unit)
    colour=cv.cvtColor(edge,cv.COLOR_BGR2LAB).astype('float32')
    if (np.linalg.norm(colour[:,:,1:]-128,axis=2)>25).mean()<.69:
        return None
    # Once an uneven, strongly coloured rim has been detected, an aborted
    # source check must not silently preserve GOOD.
    def unresolved(reason):
        return dict(status='unmeasured',reason=reason) if uneven else None

    raw=cv.imread(str(source),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise OSError('Could not read the CD scan')
    matrix=register_paper(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY),
                          image[:,:,3]>=128,exact_matches=bool(rim_trim_px))
    if matrix is None:
        return unresolved('Cannot align the uneven CD rim to the scan.')
    reading=printed_circle(raw,matrix,seed,ppm,unit)
    if reading is None:
        return unresolved('Cannot confirm the uneven CD rim in the scan.')
    fit,measured,residual=reading
    shift=np.linalg.norm(fit[:2]-seed[:2])
    retained=seed[2]-fit[2]+shift
    if not (.22*ppm <= shift <= 1.15*ppm and .48*ppm <= retained <= 1.65*ppm):
        return unresolved('The uneven CD rim cannot be safely re-centred.')
    # At this point the TIFF confirms a displaced print boundary. A
    # previously trimmed mask must pass the local ink check before saving,
    # even if the original contour happened to be round overall.
    profile=None
    if rim_trim_px:
        evidence=ink_profile(raw,matrix,fit,ppm,unit)
        if evidence is None:
            return dict(status='unmeasured',reason='Not enough matching ink edges around the CD.')
        profile,depth,valid=evidence
    fixed=render(image,raw,matrix,fit,ppm,profile)
    check=output_disc_circle(fixed,dpi) if fixed is not None else None
    if check is None:
        return dict(status='unmeasured',reason='The corrected CD outline is not round.') if rim_trim_px else None
    if profile is None and abs(check[2]-fit[2])>.09*ppm:
        return None
    details={}
    if profile is not None:
        origin,_=render_bounds(fit,ppm,profile)
        centre=fit[:2]-origin
        if np.linalg.norm(check[:2]-centre)>.09*ppm:
            return dict(status='unmeasured',reason='The corrected CD centre does not match the scan.')
        # Read back the candidate alpha at every supported angle. Reject a
        # sustained gap on either side of the ink edge before replacing the PNG.
        offsets=np.arange(-round(.35*ppm),round(.35*ppm)+.25,.25)
        alpha=polar(fixed[:,:,3],centre,fit[2],offsets,unit)
        edge_depth=rim_offsets(alpha,offsets)
        if edge_depth is None:
            return dict(status='unmeasured',reason='The corrected CD rim has an incomplete or ambiguous edge.')
        radius_error=abs(float(np.mean(edge_depth)))
        if radius_error>.09*ppm:
            return dict(status='unmeasured',reason='The corrected CD radius does not match the scan.')
        delta=edge_depth-depth
        for sector,mask in zip(np.split(abs(delta),36),np.split(valid,36)):
            if np.median(sector[mask])>.06*ppm or np.quantile(sector[mask],.9)>.12*ppm:
                return dict(status='unmeasured',reason='The corrected CD rim still crosses the measured print boundary.')
        details=dict(profile_samples=int(valid.sum()),radius_error_px=round(radius_error,3),
                     profile_error_p90_px=round(float(np.quantile(abs(delta[valid]),.9)),3))
    save(path,fixed,False)
    return dict(status='verified', source_samples=int(measured.sum()),
                centre_shift_mm=round(float(shift)/ppm,3),
                widest_old_rim_mm=round(float(retained)/ppm,3),
                measurement_error_px=round(float(np.quantile(residual[measured],.90)),3),
                size_mm=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]],**details)
