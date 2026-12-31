"""Secondary registration and source-matched fringe checks for pale LP jackets."""
import cv2 as cv
import numpy as np


def backing(raw):
    # Opposite halves may be scanned in different orientations.
    samples = raw[::16,::16].astype(np.int16)
    edges = np.vstack([np.rot90(samples,n)[:28].reshape(-1,3) for n in range(4)])
    b,g,r = edges.T
    violet = edges[(b-r>=12)&(b-g>=17)&(r>105)&(r>g)&(b<247)]
    if len(violet) >= .12*len(edges):
        tone = np.median(violet,axis=0)
        if np.median(np.linalg.norm((violet-tone) - (violet-tone).mean(axis=1,keepdims=True),axis=1))<6:
            return tone
    return None


def quiet_registration(raw,gray,ppm,tone):
    # A small area of print can constrain translation, scale and rotation,
    # but not a perspective warp. Never use this fit as a donor for pixels.
    if tone is None or np.mean(gray>210)<.65:
        return None
    scale=min(.38,3000/max(gray.shape))
    det=cv.SIFT_create(nfeatures=7500,contrastThreshold=.007)
    def features(img):
        return det.detectAndCompute(cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA),None)
    a,x=features(cv.cvtColor(raw,cv.COLOR_BGR2GRAY))
    b,y=features(gray)
    if x is None or y is None or min(len(x),len(y))<60:
        return None
    pairs=cv.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64)).knnMatch(x,y,k=2)
    pairs=[p for p,q in pairs if p.distance<.74*q.distance]
    if len(pairs)<60:
        return None
    src=np.float32([a[m.queryIdx].pt for m in pairs])/scale
    dst=np.float32([b[m.trainIdx].pt for m in pairs])/scale
    M,t=cv.estimateAffinePartial2D(src,dst,ransacReprojThreshold=.17*ppm)
    if M is None or t.sum()<max(60,.45*len(src)) or abs(np.linalg.norm(M[0,:2])-1)>.006:
        return None
    pts=dst[t.ravel()>0]
    if np.max(np.ptp(pts,axis=0)) < 45*ppm or cv.contourArea(cv.convexHull(pts))<300*ppm**2:
        return None
    # Require the backing to change to light paper at the predicted cut.
    inv=cv.invertAffineTransform(M)
    h,w=gray.shape
    for side,(length,extent) in enumerate(((w,h),(h,w),(w,h),(h,w))):
        along=np.arange(0,length,ppm)
        u,v=np.meshgrid(along,np.arange(-2,2.1,.2)*ppm)
        px,py=((u,v),(w-1-v,u),(w-1-u,h-1-v),(v,h-1-u))[side]
        grid=np.stack((px,py),axis=2).astype(np.float32)
        band=cv.remap(raw,cv.transform(grid,inv),None,cv.INTER_LINEAR).astype(float)
        outside=np.linalg.norm(band[:6]-tone,axis=2)<39
        inside=(band[-6:].min(axis=2)>190)&(band[-6:,:,0]-band[-6:,:,2]<8)
        if np.sum((outside.sum(0)>=3)&(inside.sum(0)>=4))>=35:
            return side
    return None


def corner_trim(image,tones,ppm):
    """Only recut a straight blank strip, never repaint a corner."""
    if len(tones)<2 or ppm<4:
        return None
    tone=np.median(tones,axis=0)
    limit=round(.55*ppm)
    size=3*limit
    if min(image.shape[:2])<10*size:
        return None
    proposals=[]
    for turn in range(4):
        view=np.rot90(image,turn)
        box=view[:size,:size].astype(float)
        b,g,r=box.transpose(2,0,1)
        if b[0,0]-r[0,0]<10 or b[0,0]-g[0,0]<14:
            continue
        colour=box-box.mean(2,keepdims=True)
        tint=tone-tone.mean()
        score=colour@tint/(tint@tint)
        hit=(score>.15)&(b-r>=3)&(b-g>=7)
        if not hit[0,0] or np.min(box)<130 or np.median(box[limit:,limit:])<208:
            continue
        _,labels=cv.connectedComponents(hit.astype('uint8'))
        yy,xx=np.where(labels==labels[0,0])
        if max(yy.max(),xx.max())>=size-1:
            continue
        options=[]
        for axis,count,strip in ((0,int(yy.max())+1,view),(1,int(xx.max())+1,view.swapaxes(0,1))):
            if count>limit:
                continue
            band=strip[:count+2]
            if band.min()<110 or np.percentile(band,1)<180 or np.percentile(band,50)<218:
                continue
            remaining = hit[count:,:] if axis==0 else hit[:,count:]
            if np.ptp(band,axis=2).max()>64 or remaining.any():
                continue
            options.append((count,axis))
        if options:
            count,axis=min(options)
            trimmed=view[count:] if not axis else view[:,count:]
            proposals.append((np.rot90(trimmed,-turn),dict(method='straight shadow trim',
                              reason='scanner backing at blank corner',pixels=count,
                              side=('top','right','bottom','left')[(turn-axis)%4])))
    return proposals[0] if len(proposals)==1 else None


def corner_mattes(image, tones, sources, ppm):
    """Leave a worn white corner intact. Mask only backing connected to the outside."""
    if len(tones)<2 or ppm<10:
        return []
    tone=np.median(tones,axis=0)
    if np.max(np.ptp(tones,axis=0))>40:
        return []
    def purple(box):
        b,g,r=box.astype(float).transpose(2,0,1)
        return (b-r>=3)&(b-g>=7)&(r>=g)&(g>108)&(b-g<55)
    n=round(9*ppm)
    if min(image.shape[:2])<4*n:
        return []
    masks=[]
    for turn in range(4):
        box=np.rot90(image,turn)[:n,:n]
        hit=purple(box)
        if not hit[0,0] or np.median(box)<218:
            continue
        _,labels=cv.connectedComponents(cv.morphologyEx(hit.astype('uint8'),cv.MORPH_CLOSE,np.ones((3,3),'uint8')))
        mask=labels==labels[0,0]
        y,x=np.nonzero(mask)
        if len(y)<24 or max(y.max(),x.max())>=n-2 or min(y.max(),x.max())>2*ppm:
            continue
        if np.max(abs(np.median(box[hit & mask],axis=0)-tone))>52:
            continue
        # The same corner must continue into the backing outside an original
        # TIFF. Isolated purple ink and cuts without a registered margin stay.
        confirmed=False
        for strip,valid,zero in sources[turn]:
            if not np.all(valid[:x.max()+1]):
                continue
            outside=strip[:round(.6*ppm),:x.max()+1]
            if purple(outside).mean()<.85:
                continue
            raw=purple(strip[zero:,:n])
            if y.max()<raw.shape[0] and cv.dilate(raw.astype('uint8'),np.ones((5,5),'uint8'))[y,x].mean()>.8:
                confirmed=True
                break
        if not confirmed:
            continue
        # Restrict the matte to the outermost connected patch. Never
        # remove a dark printed pixel to bridge a break in the backing.
        mask &= hit
        # A cast shadow can turn backing neutral just outside a square
        # white corner. Accept only a compact patch with two sharp returns
        # to blank stock, physically continuous with the registered backing.
        if max(x.max(),y.max())<1.2*ppm:
            neutral=(box.min(2)>125)&(box.max(2)<220)&(np.ptp(box,axis=2)<30)
            _,components=cv.connectedComponents((neutral | mask).astype('uint8'))
            if components[0,0]:
                patch=components==components[0,0]
                v,u=np.nonzero(patch)
                h,w=int(v.max())+1,int(u.max())+1
                if (max(h,w)<1.2*ppm and len(v)>.78*h*w and mask.sum()>.28*len(v)
                        and np.mean(mask & patch)>.9*np.mean(mask)
                        and np.percentile(box[h+1:h+4,:w],5)>221
                        and np.percentile(box[:h,w+1:w+4],5)>221):
                    mask |= patch
        vertical=x.max()<y.max()
        runs=mask.T if vertical else mask
        row=np.arange(n)[:,None]
        depth=np.max((row+1)*runs,axis=0).astype('float32')
        smooth=cv.GaussianBlur(depth[None],(0,0),max(1.,.07*ppm),
                               borderType=cv.BORDER_REPLICATE)[0]
        boundary=np.maximum(depth,smooth)
        opacity=np.uint8(np.rint(255*np.clip(row+1-boundary,0,1)))
        if vertical:
            opacity=opacity.T
        extra=(opacity<255)&~mask
        if np.any(extra):
            pixels=box[extra]
            if (pixels.min()<125 or np.ptp(pixels,axis=1).max()>56 or
                    extra.sum()>max(18,.4*mask.sum())):
                continue
        masks.append((turn,opacity))
    return masks
