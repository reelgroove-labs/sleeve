"""Recover small stationary glass marks from another view of the same grooves."""
import cv2 as cv
import numpy as np


def stationary(images, ppm):
    # In glass coordinates a residue repeats even though the disc moves.
    step = max(1, round(ppm / 12))
    h, w = images[0].shape[:2]
    size = (w // step, h // step)
    votes = np.zeros(size[::-1], np.uint8)
    for image in images:
        g = cv.cvtColor(cv.resize(image, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        peaks = (cv.subtract(g, cv.medianBlur(g, 11)) >= 17) & (g < 150)
        votes += cv.dilate(peaks.astype(np.uint8), None)
    fixed = (votes >= max(3, len(images)//2+1)).astype(np.uint8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21))
    _, labels, stats, _ = cv.connectedComponentsWithStats(cv.dilate(fixed, kernel))
    for i, (x, y, a, b, _) in enumerate(stats[1:], 1):
        if not (35 <= min(a,b) and max(a,b) <= 165):
            continue
        yy, xx = np.where(fixed[y:y+b,x:x+a] & (labels[y:y+b,x:x+a] == i))
        if len(xx) < 280:
            continue
        centre = np.array([np.median(xx)+x, np.median(yy)+y])*step
        if np.min(np.minimum(centre, [w,h]-centre)) < 7*ppm:
            continue
        yield centre, (np.column_stack((xx+x, yy+y))*step)


def recover(out, images, transforms, ppm):
    if len(images)<3 or ppm < 10 or len({im.shape for im in images}) != 1:
        return 0
    H,W = out.shape[:2]
    half = round(7*ppm)
    width = 2*half+1
    total = 0
    for centre, dots in stationary(images, ppm):
        mapped = np.array([m[:2,:2]@centre+m[:2,2] for m in transforms])
        if np.max(np.ptp(mapped,axis=0)) < 2*half:
            continue
        for j, pos in enumerate(mapped):
            x,y = np.rint(pos).astype(int)-half
            shift = np.eye(3)
            shift[:2,2] = [x,y]
            seeds = np.zeros((width,width),np.uint8)
            xy = np.rint(dots @ transforms[j][:2,:2].T + transforms[j][:2,2]-[x,y]).astype(int)
            xy = xy[((xy>=0)&(xy<width)).all(axis=1)]
            seeds[xy[:,1],xy[:,0]] = 1
            near = cv.dilate(seeds,np.ones((7,7),np.uint8))>0
            src = out[max(y,0):y+width,max(x,0):x+width]
            if x+width<=0 or y+width<=0 or not src.size:
                continue
            sl = np.s_[max(-y,0):max(-y,0)+len(src),max(-x,0):max(-x,0)+src.shape[1]]
            rgb = src[:,:,:3]
            valid = src[:,:,3]>0
            g = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
            peaks = (cv.subtract(g,cv.medianBlur(g,11))>=12)&valid&near[sl]
            if peaks.sum()<60 or np.median(g[valid])>115:
                continue
            # Only use a different physical area of the glass, in full coverage.
            options = []
            for i,(im,m) in enumerate(zip(images,transforms)):
                if np.linalg.norm(mapped[i]-pos)<2*half:
                    continue
                inv = np.linalg.inv(m)@shift
                u,v = inv[:2,:2]@[half,half]+inv[:2,2]
                if min(u,v,im.shape[1]-u,im.shape[0]-v)<1.5*half:
                    continue
                donor = cv.warpAffine(im,inv[:2],(width,width),flags=cv.WARP_INVERSE_MAP|cv.INTER_LANCZOS4)[sl]
                delta = rgb.astype(np.float32)-donor
                ring = valid & ~near[sl] & (g<115) & (donor.max(axis=2)<120)
                if ring.sum()<500:
                    continue
                offset = np.median(delta[ring],axis=0)
                diff = (delta-offset).mean(axis=2)
                if abs(offset).max()>12 or np.median(abs(diff[ring]))>8:
                    continue
                confirmed = peaks & (diff>9) & (donor.max(axis=2)<135)
                if confirmed.sum()<60 or confirmed.sum()<.65*peaks.sum():
                    continue
                options.append((np.median(abs(diff[ring])),confirmed,diff,donor,offset))
            if not options:
                continue
            _,confirmed,diff,donor,offset = min(options,key=lambda o:o[0])
            # Use only measured overlapping detail inside the cluster. Preserve
            # the original contour, transparency, and all surrounding detail.
            hull = cv.convexHull(cv.findNonZero(confirmed.astype(np.uint8)))
            mask = cv.fillConvexPoly(np.zeros_like(g),hull,1)
            dist = cv.distanceTransform(1-mask,cv.DIST_L2,5)
            # Estimate the local tone difference from nearby unmarked vinyl.
            support = (ring & (abs(diff)<22)).astype(np.float32)
            def smooth(a):
                return cv.GaussianBlur(a,(0,0),ppm*.6)
            field = smooth(diff*support)/np.maximum(smooth(support),.02)
            offset = offset + field[:,:,None]
            # A different illumination angle can make the grooves shine.
            # Match their contrast using the uncontaminated surroundings.
            clean = donor.astype(np.float32)
            mean = cv.GaussianBlur(clean,(0,0),ppm*.18)
            detail = clean-mean
            base = rgb.astype(np.float32)
            contrast = lambda a: np.percentile(abs(a[ring]),80)
            ratio = contrast(base-cv.GaussianBlur(base,(0,0),ppm*.18))/max(.5,contrast(detail))
            offset = offset + (np.clip(ratio,.3,1.)-1)*detail
            weight = np.clip(1-dist/ppm,0,1)*valid*(donor.max(axis=2)<120)
            weight[cv.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)==0]=0
            changed = weight>0
            rgb[changed] = np.clip(np.rint(rgb[changed]-(rgb[changed]-donor[changed].astype(np.float32)-offset[changed])*weight[changed,None]),0,255)
            total += int(changed.sum())
    return total
