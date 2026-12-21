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


def render(image, raw, transform, fit, ppm):
    cx,cy,radius=fit
    radius+=.025*ppm
    xmin,ymin=np.floor(fit[:2]-radius-1).astype(int)
    xmax,ymax=np.ceil(fit[:2]+radius+1).astype(int)
    width,height=xmax-xmin+1,ymax-ymin+1
    crop=image[max(0,ymin):ymax+1,max(0,xmin):xmax+1]
    placed=np.zeros((height,width,4),np.uint8)
    ix,iy=max(0,-xmin),max(0,-ymin)
    placed[iy:iy+crop.shape[0],ix:ix+crop.shape[1]]=crop
    yy,xx=np.ogrid[np.float32(ymin):np.float32(ymax+1),np.float32(xmin):np.float32(xmax+1)]
    distance=np.hypot(xx-cx,yy-cy)
    alpha=placed[:,:,3]
    outer=distance>=radius-2.6*ppm
    outline=np.uint8(np.rint(255*np.clip(radius+.5-distance,0,1)))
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


def repair_printed_disc(path, source, dpi):
    """Use a separately proven round boundary, preserving the original hub and text."""
    if not dpi or not 300<=dpi<=1200:
        return None
    path=Path(path)
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=4 or image.dtype!=np.uint8:
        return None
    ppm=dpi/25.4
    circle=output_disc_circle(image,dpi)
    if circle is None:
        return None
    seed=np.asarray(circle)
    theta=np.arange(720)*2*np.pi/720
    unit=np.column_stack((np.cos(theta),np.sin(theta)))
    edge=polar(image[:,:,:3],seed[:2],seed[2],-np.rint(ppm*np.linspace(1.45,1.9,5)),unit)
    colour=cv.cvtColor(edge,cv.COLOR_BGR2LAB).astype('float32')
    if (np.linalg.norm(colour[:,:,1:]-128,axis=2)>25).mean()<.69:
        return None
    raw=cv.imread(str(source),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        return None
    matrix=register_paper(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY),
                          image[:,:,3]>=128)
    if matrix is None:
        return None
    reading=printed_circle(raw,matrix,seed,ppm,unit)
    if reading is None:
        return None
    fit,measured,residual=reading
    shift=np.linalg.norm(fit[:2]-seed[:2])
    retained=seed[2]-fit[2]+shift
    if not (.22*ppm <= shift <= 1.15*ppm and .48*ppm <= retained <= 1.65*ppm):
        return None
    fixed=render(image,raw,matrix,fit,ppm)
    check=output_disc_circle(fixed,dpi) if fixed is not None else None
    if check is None or abs(check[2]-fit[2])>.09*ppm:
        return None
    save(path,fixed,False)
    return dict(status='verified', source_samples=int(measured.sum()),
                centre_shift_mm=round(float(shift)/ppm,3),
                widest_old_rim_mm=round(float(retained)/ppm,3),
                measurement_error_px=round(float(np.quantile(residual[measured],.90)),3),
                size_mm=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]])
