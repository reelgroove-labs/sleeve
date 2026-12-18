"""Measure orientation from coloured print and three distinct OCR anchors."""
from __future__ import annotations

import math
import time

import cv2 as cv
import numpy as np

from scan_disc_text_recovery import (
    Decision, Print, analysis_rotation, difference, stable_area,
    FULL, choose, geometry_angles, gradient_angle, heading_angle, match_lines,
    normal, read_region, row_center,
)

DETAILS=((.30,.66,.72,.84),(.30,.16,.72,.34),(.08,.38,.35,.64),(.65,.38,.92,.64))
BASIS='artiest en catalogusnummer bij bevestigde titel'
# Separate printed blocks can differ slightly. The combined correction must
# leave both within half a degree of horizontal.
MAX_BLOCK_SPREAD=.85


def channels(image):
    bgr=image[:,:,:3]
    if bgr.dtype==np.uint16:
        bgr=(bgr>>8).astype(np.uint8)
    _,red_green,blue_yellow=cv.split(cv.cvtColor(bgr,cv.COLOR_BGR2LAB))
    opponent=cv.addWeighted(red_green,.5,255-blue_yellow,.5,0)
    return red_green,blue_yellow,opponent,cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)


def anchor_groups(lines,metadata):
    known_catalogues={normal(label.get('catno') or '') for label in metadata.get('labels',[])}
    split_by_role={}
    for line in lines:
        roles=match_lines([line],metadata)
        if 'catalogusnummer' in roles and normal(line.text) not in known_catalogues:
            roles.pop('catalogusnummer')
        for role in ('artiest','titel','catalogusnummer'):
            if role in roles:
                options=split_by_role.setdefault(role,[])
                x,y=row_center(line)
                if all(abs(x-other_x)>.016 or abs(y-other_y)>.009
                       for other_x,other_y,_ in options):
                    options.append((x,y,line))
    return split_by_role


def corroborated_baseline(views,line,shape):
    height,width=shape[:2]
    l,t,r,b=line.box
    box=round(l*width),round(t*height),round(r*width),round(b*height)
    peaks=[angle for view in views if (angle:=gradient_angle(view,box)) is not None]
    if len(peaks)<2 or max(peaks)-min(peaks)>.6:
        return None
    median=float(np.median(peaks))
    glyph=[angle for view in views if (angle:=heading_angle(view,box)) is not None]
    if not any(abs(angle-median)<=.75 for angle in glyph):
        return None
    if any(abs(angle-median)>2.0 for angle in glyph):
        return None
    return median


def inspect_colour(image,angle,metadata,detailed,deadline=math.inf):
    size=min(1580,image.shape[0])
    source=image if detailed else cv.resize(image,(size,size),interpolation=cv.INTER_AREA)
    turned=analysis_rotation(source,angle)
    _,yellow,opponent,grey=channels(turned)
    valid=stable_area(turned)&(turned[:,:,3]>.95*np.iinfo(turned.dtype).max)
    lines=[]
    for view,mode in ((yellow,'dark'),(yellow,'light'),(opponent,'light'),(grey,'dark')):
        lines.extend(read_region(view,valid,FULL,mode,deadline))
    if detailed:
        for roi in DETAILS:
            lines.extend(read_region(yellow,valid,roi,'light',deadline))
            lines.extend(read_region(opponent,valid,roi,'tesseract',deadline))
            lines.extend(read_region(yellow,valid,roi,'tesseract',deadline))
    groups=anchor_groups(lines,metadata)
    # A title confirms the reading direction. It may be deliberately hand
    # lettered, so two other recognized rows must establish the fine angle.
    if len(groups)<3:
        return [],len(groups)
    native=analysis_rotation(image,angle)
    views=channels(native)
    result=[]
    artists=groups['artiest']
    titles=groups['titel']
    catalogues=groups['catalogusnummer']
    for artist_x,artist_y,artist in artists:
        for catalogue_x,catalogue_y,catalogue in catalogues:
            separate=abs(artist_y-catalogue_y)>.045
            title_separate=any(
                np.hypot(title_x-artist_x,title_y-artist_y)>.034
                and np.hypot(title_x-catalogue_x,title_y-catalogue_y)>.034
                for title_x,title_y,_ in titles)
            if not separate or not title_separate:
                continue
            first=corroborated_baseline(views,artist,native.shape)
            second=corroborated_baseline(views,catalogue,native.shape)
            if first is not None and second is not None and abs(first-second)<=MAX_BLOCK_SPREAD:
                result.append(Print((angle-(first+second)/2)%360,2,abs(first-second),BASIS))
    return result,len(groups)


def colour_print(image,metadata,deadline=math.inf):
    geometry=geometry_angles(image)
    if len(geometry)>=2:
        # Try both directions of the strongest measured axis. OCR returns
        # cleaner word boxes when a small residual tilt is removed first.
        for offset in (0,1,-1,2,-2):
            nearby=[]
            for axis in geometry[:2]:
                if time.monotonic()>=deadline:
                    return choose(nearby)
                found,_=inspect_colour(image,(axis+offset)%360,metadata,True,deadline)
                nearby.extend(found)
            if nearby:
                return choose(nearby)
    placements=list(dict.fromkeys([*geometry,*range(0,360,15)]))
    possible=[]
    ranked=[]
    for angle in placements:
        if time.monotonic()>=deadline:
            return choose(possible)
        found,score=inspect_colour(image,angle,metadata,False,deadline)
        possible.extend(found)
        ranked.append((score,angle))
    proposal=choose(possible)
    if proposal is not None:
        return proposal
    visited=[]
    ranked.sort(key=lambda item:item[0],reverse=True)
    hints=[angle for _,angle in ranked[:5]]
    nearby=[(angle+offset)%360 for angle in geometry[:2] for offset in (2,-2)]
    for angle in [*hints[:2],*nearby,*hints[2:]]:
        if time.monotonic()>=deadline:
            break
        if any(abs(difference(angle,other))<.8 for other in visited):
            continue
        visited.append(angle)
        found,_=inspect_colour(image,angle,metadata,True,deadline)
        possible.extend(found)
        if len(visited)==9:
            break
    return choose(possible)


def render_colour(image,reading,metadata,deadline=math.inf):
    from scan_cd_opencv import rotate_disc

    if reading is None or time.monotonic()>=deadline:
        return image,Decision('DOUBT',0.,'Geen twee evenwijdige drukregels met drie tekstankers bevestigd.'),None
    result=rotate_disc(image,reading.angle)
    proofs=[]
    for pose in (0,-1,1,-2,2):
        if time.monotonic()>=deadline:
            break
        found,_=inspect_colour(result,pose,metadata,True,deadline)
        proofs.extend(found)
        if choose(proofs) is not None:
            break
    final=choose(proofs)
    error=abs(difference(final.angle,0)) if final else None
    if error is None or error>.55 or time.monotonic()>=deadline:
        return image,Decision('DOUBT',0.,'De eindcontrole met kleurcontrast bevestigde de nieuwe stand onvoldoende.'),error
    return result,Decision('GOOD',reading.angle,f'Bevestigd door {BASIS}.',BASIS),error
