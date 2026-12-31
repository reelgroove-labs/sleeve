"""Last, bounded orientation check for an undecided card or a loose round print."""
import re
import time
import math
import cv2 as cv
import numpy as np
from scan_disc_text_recovery import tesseract_rows

def _read(view, deadline):
    if time.monotonic() >= deadline:
        return None
    h,w=view.shape
    rows=[]
    for row in tesseract_rows(view,deadline=deadline):
        try:
            confidence,text,quad=row.split('\t',2)
            points=np.array([p.split(',') for p in quad.split(';')],float)
            if points.shape!=(4,2) or not np.isfinite(points).all() or not .80<=float(confidence)<=1:
                continue
            points[:,1]=1-points[:,1]
            x,y,u,v=np.r_[points.min(0),points.max(0)]*[w,h,w,h]
            tokens=set(re.findall(r'[^\W\d_]{4,}',text.casefold()))
            if tokens and 0<=x<u<=w and 0<=y<v<=h and u-x>=2.2*(v-y) and v-y>=7:
                rows.append((tokens,(x,y,u,v)))
        except (ValueError,TypeError):
            continue
    return rows if time.monotonic()<deadline else None

def _gray(im):
    return cv.cvtColor(im[:,:,:3],cv.COLOR_BGR2GRAY)

def card_turn(image):
    if image.dtype!=np.uint8:return None
    deadline=time.monotonic()+10
    gray=_gray(image)
    evidence={}
    h,w=gray.shape
    side=max(w,h)
    def preview(k,size):
        mat=cv.getRotationMatrix2D((w/2,h/2),-90*k,1)
        mat[:,2]+=[(side-w)/2,(side-h)/2]
        return cv.resize(cv.warpAffine(gray,mat,(side,side)),(size,size),interpolation=cv.INTER_AREA)
    for size in (1500,1200):
        for k in range(4):
            rows=_read(preview(k,size),deadline)
            if rows is None:return None
            evidence[k,size]=set().union(*(r[0] for r in rows))
    winners=[]
    for k in range(4):
        repeated=evidence[k,1500]&evidence[k,1200]
        if not any(len(t)>=6 for t in repeated):continue
        if any(evidence[j,1500] or evidence[j,1200] for j in range(4) if j!=k):continue
        contrast=cv.createCLAHE(3,(12,12)).apply(preview(k,1500))
        more=_read(contrast,deadline)
        if not more:continue
        other=set().union(*(r[0] for r in more))-repeated
        if other:winners.append((k*90,sorted(repeated|other)))
    return winners[0] if len(winners)==1 else None

def round_turn(image,hint):
    from scan_upright import line_angle
    if image.dtype!=np.uint8 or not isinstance(hint,(float,int)) or not math.isfinite(hint):return None
    deadline=time.monotonic()+10
    gray=_gray(image)
    h,w=gray.shape
    def measure(angle,minimum=3):
        mat=cv.getRotationMatrix2D((w/2,h/2),-angle,1)
        v=cv.resize(cv.warpAffine(gray,mat,(w,h)),(1500,1500),interpolation=cv.INTER_AREA)
        rows=_read(v,deadline)
        if not rows:return None
        rgb=cv.cvtColor(v,cv.COLOR_GRAY2BGR)
        lines=[]
        for words,box in rows[:20]:
            if time.monotonic()>deadline:return None
            x,y,u,b=box
            if u-x<100 or u-x<3.5*(b-y) or any(abs((y+b)/2-t[0])<.7*(b-y) for t in lines):continue
            slope=line_angle(rgb,box,0,search=6)
            if abs(slope)<5.7:lines.append(((y+b)/2,slope,words))
        if len(lines)<minimum:return None
        mid=float(np.median([t[1] for t in lines]))
        strong=[t for t in lines if abs(t[1]-mid)<.45]
        if len(strong)<max(minimum,len(lines)*.75):return None
        return mid,set().union(*(t[2] for t in strong))
    first=measure(hint)
    if not first:return None
    angle=round((hint-first[0])%360,2)
    again=measure(angle,2)
    if not again or abs(again[0])>.35 or len(again[1]&first[1])<3:return None
    return angle,sorted(again[1]&first[1])
