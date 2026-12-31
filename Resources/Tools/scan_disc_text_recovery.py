"""Confirm CD orientation from localised print when the original path is unsure."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import csv
import io
import math
import re
from cd_ocr.location import word_reader
import subprocess
from pathlib import Path
import sys
import tempfile
import time

import cv2 as cv
import numpy as np

def difference(a,b):
    return (a-b+180)%360-180


@dataclass(frozen=True)
class Print:
    angle: float
    tracks: int
    spread: float
    basis: str = "trackregels"


@dataclass(frozen=True)
class Decision:
    verdict: str
    angle: float
    reason: str
    basis: str = ""


def analysis_rotation(image, angle):
    height,width=image.shape[:2]
    matrix=cv.getRotationMatrix2D(((width-1)/2,(height-1)/2),-angle,1)
    return cv.warpAffine(image,matrix,(width,height),flags=cv.INTER_CUBIC,
                         borderMode=cv.BORDER_CONSTANT,borderValue=(0,0,0,0))


def stable_area(image):
    height,width=image.shape[:2]
    y,x=np.ogrid[:height,:width]
    radius=np.hypot((x+.5)/width-.5,(y+.5)/height-.5)
    return (radius>=.13)&(radius<=.445)


def normal(text):
    return ''.join(char.casefold() for char in text if char.isalnum())

TIME = re.compile(r'(?<!\d)(\d{1,2})\s*[:.,]\s*([0-5]\d)(?!\d)')
NUMBER = re.compile(r'^\s*(\d{1,2})[.)\s]+')
FULL = (.07,.07,.93,.93)
REGIONS = (FULL,(.15,.49,.85,.88),(.15,.12,.85,.51),(.50,.18,.88,.86),(.12,.18,.50,.86))
BASELINE_LIMIT = .48
PRINT_RECOVERY_SECONDS = 110
FINAL_CHECK_SECONDS = 12
PHOTO_TRACK_LIMIT_DEG = 3.


@dataclass(frozen=True)
class Line:
    text: str
    points: tuple[tuple[float,float], ...]

    @property
    def box(self):
        x,y=zip(*self.points)
        return min(x),min(y),max(x),max(y)

    @property
    def slope(self):
        (x0,y0),(x1,y1),*_=self.points
        return math.degrees(math.atan2(y0-y1,x1-x0))


@dataclass(frozen=True)
class Match:
    role: str
    line: Line
    priority: int


def edit_score(expected, actual):
    return SequenceMatcher(None,expected,actual,autojunk=False).ratio()


def similarity(actual,expected,*,partial=False):
    if actual==expected:
        return bool(actual)
    if min(len(actual),len(expected))<=4:
        return False
    if partial and len(expected)>=8 and 2*len(actual)>=len(expected)+3 and len(actual)<len(expected):
        return edit_score(expected[:len(actual)],actual)>=.82
    return edit_score(expected,actual)>=(.80 if len(expected)<=6 else .85)


def printed_artist_or_title(text,heading):
    body=normal(text.strip())
    expected=normal(heading)
    # A title embedded in credits or a track description does not count as a heading.
    return bool(expected) and len(body)<=len(expected)+2 and similarity(body,expected)


def track_matches(text,followers,tracks):
    number=NUMBER.match(text)
    duration=TIME.search(text)
    code=(int(duration[1]),int(duration[2])) if duration else None
    trimmed=text[number.end():] if number else text
    label=normal(TIME.sub('',trimmed))
    positions=[]
    for track in tracks:
        title,separator,edition=track['title'].partition('(')
        core=normal(title)
        if not core:
            continue
        version=normal(edition) if separator else ''
        stem=label[:len(core)]
        close=similarity(stem,core,partial=True) or similarity(label,core,partial=True)
        if not close:
            continue
        explicit=bool(number and str(int(number[1]))==track.get('position'))
        digits=TIME.search(track.get('duration',''))
        right_time=bool(code and digits and (int(digits[1]),int(digits[2]))==code)
        printed_variants=[label[len(core):]]+[normal(row.text) for row in followers]
        correct_version=bool(version and any(
            x==version or (len(x)>=4 and similarity(x[:len(version)],version,partial=True))
            for x in printed_variants))
        # A repeated short song title is evidence only when the scan also
        # distinguishes the track by its number, duration, or version.
        quality=4*explicit+3*right_time+2*correct_version
        if quality==0 and code is None and not number and label==normal(track['title']):
            quality=1
        if quality and (not number or explicit):
            positions.append((quality,track['position']))
    positions.sort(reverse=True)
    return positions[0] if positions and (len(positions)==1 or positions[0][0]>positions[1][0]) else None


def glyph_view(grey, mask, mode):
    if mode=='dark' or mode=='light':
        background=cv.GaussianBlur(grey,(0,0),12).astype(np.float32)
        ink=grey-background
        contrast=np.clip(210+(6 if mode=='dark' else -6)*ink,0,255).astype(np.uint8)
    else:
        contrast=cv.createCLAHE(2.4,(12,12)).apply(grey)
        if np.median(grey[mask])<85:
            contrast=255-contrast
    return np.where(mask,contrast,255)



def embedded_rows(image,timeout=8):
    runtime=Path(__file__).with_name('cd_ocr') / 'recognize.py'
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder) / 'print.png'
        if not cv.imwrite(str(path),image):
            return []
        try:
            job=subprocess.run([sys.executable,str(runtime),str(path),'--boxes'],
                               capture_output=True,text=True,timeout=timeout,check=True)
        except (OSError,subprocess.SubprocessError):
            return []
    return job.stdout.splitlines()


def tesseract_rows(image,deadline=math.inf):
    executable = word_reader()
    if executable is None:
        remaining=deadline-time.monotonic()
        return embedded_rows(image,min(8,remaining)) if remaining>0 else []
    ok,encoded=cv.imencode('.png',image)
    if not ok:
        return []
    remaining=deadline-time.monotonic()
    if remaining<=0:
        return []
    try:
        job=subprocess.run([executable,'stdin','stdout','--psm','11','tsv'],
                           input=encoded.tobytes(),capture_output=True,timeout=min(5,remaining),check=True)
    except (OSError,subprocess.SubprocessError):
        return []
    blocks={}
    height,width=image.shape
    for word in csv.DictReader(io.StringIO(job.stdout.decode(errors='replace')),delimiter='	'):
        if not word.get('text','').strip() or word.get('level')!='5':
            continue
        try:
            confidence=float(word['conf'])/100
            x,y,w,h=(int(word[p]) for p in ('left','top','width','height'))
        except (ValueError,TypeError):
            continue
        if confidence>=.35:
            block=(word['block_num'],word['par_num'],word['line_num'])
            blocks.setdefault(block,[]).append((word['text'],confidence,x,y,x+w,y+h))
    lines=[]
    for group in blocks.values():
        text,confidence,x,y,end,bottom=zip(*group)
        x0,y0,x1,y1=min(x)/width,1-min(y)/height,max(end)/width,1-max(bottom)/height
        quad=';'.join(f'{a},{b}' for a,b in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)))
        lines.append(f'{max(confidence)}	{" ".join(text)}	{quad}')
    return lines

def read_region(grey,mask,region,mode,deadline=math.inf):
    from scan_disc_baseline import fast_vision_rows

    if time.monotonic()>=deadline:
        return []
    height,width=grey.shape
    x0,y0,x1,y1=region
    left,top,right,bottom=round(x0*width),round(y0*height),round(x1*width),round(y1*height)
    slab=grey[top:bottom,left:right]
    valid=mask[top:bottom,left:right]
    if not valid.any():
        return []
    contrast=glyph_view(slab,valid,"clahe" if mode=="tesseract" else "dark" if mode=="tesseract-dark" else mode)
    zoom=min(2.,1850/max(contrast.shape))
    view=cv.resize(contrast,None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
    output=[]
    remaining=deadline-time.monotonic()
    if remaining<=0:
        return []
    rows=(tesseract_rows(view,deadline=deadline) if mode.startswith('tesseract')
          else fast_vision_rows(view,timeout=min(4,remaining))) or ()
    for raw in rows:
        try:
            confidence,text,quad=raw.split('\t')
            points=[tuple(map(float,value.split(','))) for value in quad.split(';')]
            if len(points)!=4 or float(confidence)<.43:
                continue
        except ValueError:
            continue
        coords=tuple(((left+x*(right-left))/width,(top+(1-y)*(bottom-top))/height) for x,y in points)
        line=Line(text,coords)
        l,t,r,b=line.box
        if (.024<=r-l<=.75 and .005<=b-t<=.11 and abs(line.slope)<25
                and all(math.hypot(x-.5,y-.5)<.454 for x,y in coords)):
            output.append(line)
    return output


def row_center(line):
    left,top,right,bottom=line.box
    return (left+right)/2,(top+bottom)/2


def match_lines(lines,metadata):
    tracks=[t for t in metadata.get('tracklist',[]) if t.get('title') and str(t.get('position','')).isdigit()]
    artists=[re.sub(r'\s+\(\d+\)$','',a.get('name','')) for a in metadata.get('artists',[])]
    title=metadata.get('title','')
    catalogues={value for label in metadata.get('labels',[])
                if (value:=normal(label.get('catno') or '')) and (
                    sum(c.isdigit() for c in value)>=5
                    or (sum(c.isdigit() for c in value)>=4 and sum(c.isalpha() for c in value)>=3))}
    winners={}
    for line in lines:
        left,top,right,bottom=line.box
        _,cy=row_center(line)
        neighbors=[other for other in lines if other is not line and abs(row_center(other)[1]-cy)<.012]
        # OCR often places a track number or duration in a separate box.
        before=[other for other in neighbors if 0<=left-other.box[2]<.055 and re.fullmatch(r'\s*\d{1,2}[.)]?\s*',other.text)]
        after=[other for other in neighbors if -.008<=other.box[0]-right<.105 and TIME.search(other.text)
               and other.box[2]-other.box[0]<.13]
        adjacent=[other for other in lines if .002<other.box[1]-bottom<.032 and abs(other.box[0]-left)<.072]
        prefix=(max(before,key=lambda r:r.box[2]).text+' ') if before and not NUMBER.match(line.text) else ''
        suffix=(' '+min(after,key=lambda r:r.box[0]).text) if after and not TIME.search(line.text) else ''
        result=track_matches(prefix+line.text+suffix,adjacent,tracks)
        matches=[]
        if result:
            quality,position=result
            matches.append(Match('track '+position,line,quality))
        if printed_artist_or_title(line.text,title):
            matches.append(Match('titel',line,2))
        if any(printed_artist_or_title(line.text,artist) for artist in artists):
            matches.append(Match('artiest',line,2))
        if any(number in normal(line.text) for number in catalogues):
            matches.append(Match('catalogusnummer',line,3))
        for match in matches:
            prior=winners.get(match.role)
            if prior is None or (match.priority,right-left)>(prior.priority,prior.line.box[2]-prior.line.box[0]):
                winners[match.role]=match
    return winners


def geometry_angles(image):
    small=cv.resize(image,(1050,1050),interpolation=cv.INTER_AREA)
    grey=cv.cvtColor(small[:,:,:3],cv.COLOR_BGR2GRAY)
    if grey.dtype==np.uint16:
        grey=(grey>>8).astype(np.uint8)
    bright=cv.createCLAHE(2.5,(15,15)).apply(grey)
    edges=cv.Canny(bright,55,140)
    edges[~stable_area(small)]=0
    segments=cv.HoughLinesP(edges,1,np.pi/720,28,minLineLength=26,maxLineGap=6)
    if segments is None:
        return []
    ends=segments.reshape(-1,4).astype(float)
    vector=ends[:,2:]-ends[:,:2]
    lengths=np.linalg.norm(vector,axis=1)
    angle=(np.degrees(np.arctan2(-vector[:,1],vector[:,0]))%180)
    axis=np.arange(0.,180.,2.)
    distance=abs((angle[None,:]-axis[:,None]+90)%180-90)
    scores=(distance<3)@np.minimum(lengths,135)
    winners=[]
    for k in np.argsort(scores)[::-1]:
        a=axis[k]
        if all(abs((a-b+90)%180-90)>14 for b in winners):
            winners.append(float(a))
        if len(winners)==3:
            break
    return [angle+turn for angle in winners for turn in (0,180)]


def candidate_groups(matches):
    tracks=[m for role,m in matches.items() if role.startswith('track ')]
    if len(tracks)>=2:
        yield 'gerichte trackregels',tracks
    for roles,basis in ((('artiest','titel'),'artiest en titel'),
                         (('titel','catalogusnummer'),'titel en catalogusnummer')):
        if all(role in matches for role in roles):
            yield basis,[matches[role] for role in roles]



def gradient_angle(view,box):
    """Measure a baseline from edge energy with a minimum peak contrast."""
    x0,y0,x1,y1=box
    height=y1-y0
    width=x1-x0
    pad=round(.11*width+height)
    ox,oy=max(0,x0-pad),max(0,y0-pad)
    patch=view[oy:y1+pad,ox:x1+pad].astype(np.float32)
    if min(patch.shape)<18:
        return None
    edges=np.abs(cv.Sobel(patch,cv.CV_32F,0,1))
    centre=((x0+x1)/2-ox,(y0+y1)/2-oy)
    rows=slice(max(0,y0-oy-round(.36*height)),y1-oy+round(.36*height))
    cols=slice(x0-ox,x1-ox)
    angles=np.arange(-4.,4.01,.1)+.013
    scores=[]
    for theta in angles:
        warp=cv.getRotationMatrix2D(centre,theta,1)
        band=cv.warpAffine(edges,warp,(edges.shape[1],edges.shape[0]))[rows,cols]
        scores.append(float(np.var(band.sum(axis=1))))
    peak=int(np.argmax(scores))
    offset=10
    if offset<=peak<len(angles)-offset and scores[peak]>1.013*max(scores[peak-offset],scores[peak+offset]):
        return float(angles[peak])
    return None


def heading_angle(grey,box):
    """Measure the long axis of the glyphs inside a recognized heading."""
    x0,y0,x1,y1=box
    width=x1-x0
    height=y1-y0
    if width<45 or height<12:
        return None
    pad=max(2,round(.08*height))
    patch=grey[max(0,y0-pad):y1+pad,max(0,x0-pad):x1+pad]
    if min(patch.shape)<12:
        return None
    _,binary=cv.threshold(patch,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    if np.count_nonzero(binary)>binary.size/2:
        binary=255-binary
    _,labels,stats,_=cv.connectedComponentsWithStats(binary)
    components=[index for index,(left,top,w,h,area) in enumerate(stats[1:],1)
                if 2<w<.65*width and .20*height<=h<=1.12*height
                and area>=.018*height**2 and 0<top<patch.shape[0]-h]
    if len(components)<4:
        return None
    y,x=np.nonzero(np.isin(labels,components))
    if np.ptp(x)<.68*width:
        return None
    _,(rect_width,rect_height),slope=cv.minAreaRect(np.column_stack((x,y)).astype(np.float32))
    if rect_height>rect_width:
        slope+=90
    if max(rect_width,rect_height)<2*min(rect_width,rect_height):
        return None
    return float((slope+90)%180-90)


def heading_baseline(grey,contrast,box):
    """Use glyphs to exclude slanted designs and actual ink lines for fine tilt."""
    from scan_disc_baseline import straight_ink_angle

    glyph_axis=heading_angle(grey,box)
    if glyph_axis is None or abs(glyph_axis)>6:
        return None
    projections=[angle for view in (grey,contrast)
                 if (angle:=gradient_angle(view,box)) is not None]
    if len(projections)!=2 or max(projections)-min(projections)>.5:
        return None
    projection=float(np.median(projections))
    lines=[angle for view in (grey,contrast)
           if (angle:=straight_ink_angle(view,box,.008,reach_fraction=.058)) is not None]
    if lines and all(abs(angle-projection)<=.65 for angle in lines):
        baseline=float(np.median(lines))
    else:
        baseline=projection
    return baseline if abs(baseline-glyph_axis)<=2.5 else None


def native_angle(image,angle,matches,basis,*,fine_headings=False):
    from scan_disc_baseline import straight_ink_angle

    slopes=[hit.line.slope for hit in matches]
    if max(slopes)-min(slopes)>6:
        return None
    approximate=float(np.median(slopes))
    matrix=cv.getRotationMatrix2D((.5,.5),-approximate,1)
    pose=angle+approximate
    native=analysis_rotation(image,pose)
    grey=cv.cvtColor(native[:,:,:3],cv.COLOR_BGR2GRAY)
    if grey.dtype==np.uint16:
        grey=(grey>>8).astype(np.uint8)
    h,w=grey.shape
    stronger=cv.createCLAHE(2.8,(18,18)).apply(grey)
    lines_of_print = basis in ('gerichte trackregels', 'parallel printed credits')
    primary=[]
    secondary=[]
    for hit in matches:
        points=np.asarray(hit.line.points)@matrix[:,:2].T+matrix[:,2]
        l,t=points.min(axis=0);r,b=points.max(axis=0)
        box=round(l*w),round(t*h),round(r*w),round(b*h)
        centre=(t+b)/2
        if not lines_of_print:
            slope=(heading_baseline(grey,stronger,box) if fine_headings
                   else heading_angle(grey,box))
            if slope is not None:
                secondary.append((slope,centre))
            continue
        # Native geometry is unchanged by the contrast enhancement.
        for view in (grey,stronger):
            angles=[value for ink in (view,255-view)
                    if (value:=straight_ink_angle(ink,box,.008,reach_fraction=.058)) is not None]
            if angles and max(angles)-min(angles)<=.42:
                primary.append((float(np.median(angles)),centre))
                break
        slope=gradient_angle(stronger,box)
        if slope is not None:
            secondary.append((slope,centre))
    # Headings can be intentionally slanted. Their own glyphs must agree.
    for evidence in ((primary,secondary) if lines_of_print else (secondary,)):
        parallel=[tilt for i,(tilt,y) in enumerate(evidence)
                  if any(i!=j and abs(y-other_y)>.012 and abs(tilt-other)<=BASELINE_LIMIT
                         for j,(other,other_y) in enumerate(evidence))]
        if len(parallel)>=2 and max(parallel)-min(parallel)<=BASELINE_LIMIT:
            return Print((pose-float(np.median(parallel)))%360,len(parallel),max(parallel)-min(parallel),basis)
    return None


def inspect_pose(original,angle,metadata,detailed,*,with_tesseract=False,fine_headings=False,deadline=math.inf):
    # Work in the same normalized frame at both scales.
    source=original if detailed else cv.resize(original,(1580,1580),interpolation=cv.INTER_AREA)
    turned=analysis_rotation(source,angle)
    grey=cv.cvtColor(turned[:,:,:3],cv.COLOR_BGR2GRAY)
    if grey.dtype==np.uint16:
        grey=(grey>>8).astype(np.uint8)
    valid=stable_area(turned)&(turned[:,:,3]>.95*np.iinfo(turned.dtype).max)
    ROIs=REGIONS if detailed else (FULL,)
    modes=('dark','light','clahe') if detailed else ('dark','light')
    lines=[line for roi in ROIs for mode in modes for line in read_region(grey,valid,roi,mode,deadline)]
    if with_tesseract:
        lines.extend(read_region(grey,valid,FULL,'tesseract',deadline))
        lines.extend(read_region(grey,valid,FULL,'tesseract-dark',deadline))
    matches=match_lines(lines,metadata)
    candidates=[fit for basis,rows in candidate_groups(matches)
                if (fit:=native_angle(original,angle,rows,basis,fine_headings=fine_headings))]
    score=sum(m.priority for m in matches.values())
    return candidates,score


def choose(candidates):
    if not candidates:
        return None
    ordered=sorted(candidates,key=lambda hit:(hit.basis=='gerichte trackregels',hit.tracks,-hit.spread),reverse=True)
    best=ordered[0]
    # Artist/title should not beat contradictory measured track rows.
    if any(abs(difference(item.angle,best.angle))>1.0 for item in ordered[1:]):
        return None
    return best


def targeted_print(image,metadata,deadline=math.inf):
    geometry=geometry_angles(image)
    tested=list(dict.fromkeys([*geometry,*range(0,360,15)]))
    coarse=[]
    ranks=[]
    for angle in tested:
        if time.monotonic()>=deadline:
            return choose(coarse)
        candidates,score=inspect_pose(image,angle,metadata,False,deadline=deadline)
        coarse.extend(candidates)
        ranks.append((score,angle))
    strong=choose(coarse)
    if strong:
        return strong
    ranked=[angle for score,angle in sorted(ranks,reverse=True) if score>0]
    shortlist=[]
    near_hits=[(angle+offset)%360 for angle in ranked[:4] for offset in (0,-5,5)]
    for angle in [*near_hits,*geometry,*range(15,360,45)]:
        if all(abs(difference(angle,other))>=5 for other in shortlist):
            shortlist.append(angle)
        if len(shortlist)==12:
            break
    candidates=coarse.copy()
    zoom_ranks=[]
    for angle in shortlist[:9]:
        if time.monotonic()>=deadline:
            return choose(candidates)
        found,score=inspect_pose(image,angle,metadata,True,deadline=deadline)
        candidates.extend(found)
        zoom_ranks.append((score,angle))
    current=choose(candidates)
    if current:
        return current
    selected=[angle for score,angle in sorted(zoom_ranks,reverse=True) if score>0][:4]
    for angle in selected:
        if time.monotonic()>=deadline:
            return choose(candidates)
        found,_=inspect_pose(image,angle,metadata,True,with_tesseract=True,deadline=deadline)
        candidates.extend(found)
    return choose(candidates)


def render_targeted(image,reading,metadata,deadline=math.inf):
    from scan_cd_opencv import rotate_disc

    if reading is None or time.monotonic()>=deadline:
        return image,Decision('DOUBT',0.,'Geen twee passende drukregels met dezelfde stand gevonden.'),None
    result=rotate_disc(image,reading.angle) if abs(difference(reading.angle,0))>.005 else image
    final=choose(inspect_pose(result,0,metadata,False,deadline=deadline)[0])
    if final is None:
        confirmed=[]
        for angle in (0,-3,3):
            if time.monotonic()>=deadline:
                break
            found,_=inspect_pose(result,angle,metadata,True,with_tesseract=True,deadline=deadline)
            confirmed.extend(found)
            if choose(confirmed) is not None:
                break
        final=choose(confirmed)
    error=abs(difference(final.angle,0)) if final else None
    if error is None or error>.55 or time.monotonic()>=deadline:
        return image,Decision('DOUBT',0.,'De eindcontrole bevestigde de nieuwe stand onvoldoende.'),error
    return result,Decision('GOOD',reading.angle,f'Bevestigd door {reading.basis}.',reading.basis),error


def checked_heading_tilt(image,metadata,basis,deadline):
    """Measure the two already identified headings using the printed baselines."""
    for angle,detailed in ((0,False),(0,True),(-2,True),(2,True)):
        if time.monotonic()>=deadline:
            break
        candidates,_=inspect_pose(image,angle,metadata,detailed,with_tesseract=detailed,
                                  fine_headings=True,deadline=deadline)
        fitted=choose([candidate for candidate in candidates if candidate.basis==basis])
        if fitted is not None and time.monotonic()<deadline:
            return difference(fitted.angle,0)
    return None


def verify_heading_render(original,image,decision,metadata,deadline):
    """Make any fine correction from the unrotated crop before the final check."""
    from scan_cd_opencv import rotate_disc

    correction=checked_heading_tilt(image,metadata,decision.basis,deadline)
    if correction is None or abs(correction)>2.5:
        return None
    if abs(correction)<=.22:
        return image,decision.angle,decision.basis,abs(correction)
    angle=(decision.angle+correction)%360
    candidate=rotate_disc(original,angle)
    residual=checked_heading_tilt(candidate,metadata,decision.basis,deadline)
    if residual is not None and abs(residual)<=.48:
        return candidate,angle,decision.basis,abs(residual)
    return None


def near_horizontal_tracks(image,metadata,deadline):
    for angle,tesseract in ((0,False),(0,True),(-1.5,True),(1.5,True)):
        if time.monotonic()>=deadline:
            break
        measurements,_=inspect_pose(image,angle,metadata,False,with_tesseract=tesseract,
                                    deadline=deadline)
        tracks=[fit for fit in measurements if fit.basis=='gerichte trackregels' and fit.tracks>=2]
        if tracks:
            return choose(tracks) if time.monotonic()<deadline else None
    return None


def refine_photo_track_angle(image,metadata,render):
    """Keep the photo's direction and refine its tilt only on verified track rows."""
    if image is None or image.ndim!=3 or image.shape[2]!=4:
        return None
    positions={str(t.get('position','')) for t in metadata.get('tracklist',[])
               if t.get('title') and str(t.get('position','')).isdigit()}
    if len(positions)<2:
        return None
    deadline=time.monotonic()+22
    measured=near_horizontal_tracks(image,metadata,deadline-11)
    if measured is None:
        return None
    correction=difference(measured.angle,0)
    if not .45<=abs(correction)<=PHOTO_TRACK_LIMIT_DEG:
        return None

    corrected=render(correction)
    if corrected is None or corrected.shape!=image.shape:
        return None
    final=near_horizontal_tracks(corrected,metadata,deadline)
    if final is None:
        return None
    residual=abs(difference(final.angle,0))
    if residual<=.30 and abs(correction)-residual>=.20:
        return corrected,correction,residual
    return None


def refine_photo_credit_angle(image, render):
    """Verify a larger photo tilt on parallel lines of production credits."""
    deadline = time.monotonic() + 10
    production = re.compile(r'\b(?:produc\w*|master\w*|record\w*|publish\w*)\b', re.I)
    attribution = re.compile(r'\bby\s+.+\bfor\s+\w', re.I)

    def measure(view, angle):
        turned = analysis_rotation(view, angle) if angle else view
        grey = cv.cvtColor(turned[:, :, :3], cv.COLOR_BGR2GRAY)
        if grey.dtype == np.uint16:
            grey = (grey >> 8).astype(np.uint8)
        mask = stable_area(turned)
        lines = read_region(grey, mask, FULL, 'light', deadline=deadline)
        credits = [line for line in lines if re.search(r'\bby\s+\w', line.text, re.I)
                   and len(normal(line.text)) >= 18 and line.box[2] - line.box[0] >= .14]
        if len(credits) < 2:
            return None
        # Require a separate baseline beyond the two credit reads. The
        # lettering must survive both the native fit and the final render.
        matches = [Match(str(index), line, 1) for index, line in enumerate(lines) if len(normal(line.text)) >= 8]
        fit = native_angle(view, angle, matches, 'parallel printed credits') if len(matches) >= 3 else None
        if fit is None or fit.tracks < 3:
            return None
        return difference(fit.angle, 0), credits

    if measure(image, 0) is not None:
        return None
    poses = [difference(angle, 0) for angle in geometry_angles(image)]
    for angle in (pose for pose in poses if 8 <= abs(pose) <= 24):
        first = measure(image, angle - 2) or measure(image, angle) or measure(image, angle + 2)
        if first is None or abs(first[0] - angle) > 3 or not 8 <= abs(first[0]) <= 24:
            continue
        corrected = render(first[0])
        if corrected is None or corrected.shape != image.shape:
            continue
        final = measure(corrected, 0)
        if final is None or abs(final[0]) > .40 or time.monotonic() >= deadline:
            continue
        confirmed = sum(any(edit_score(normal(row.text), normal(other.text)) >= .63 for other in final[1])
                        for row in first[1])
        named_credits = (any(production.search(row.text) for row in first[1] + final[1]) or
                         sum(bool(attribution.search(row.text)) for row in first[1]) >= 2)
        if confirmed >= 2 and named_credits:
            return corrected, first[0], abs(final[0])
    return None


def recover_print_orientation(image, metadata):
    """Return a confirmed rotation with its pixels, or the reason for keeping the original."""
    from scan_disc_colour_recovery import channels, colour_print, render_colour

    if image is None or image.ndim!=3 or image.shape[2]!=4 or not metadata.get('title'):
        return None,None
    small=cv.resize(image,(256,256),interpolation=cv.INTER_AREA)
    a,b,_,_=channels(small)
    chroma=np.abs(a.astype(np.float32)-128)+np.abs(b.astype(np.float32)-128)
    colourful=np.mean(chroma[stable_area(small)]>25)>.17
    start=time.monotonic()
    deadline=start+PRINT_RECOVERY_SECONDS
    search_cutoff=deadline-FINAL_CHECK_SECONDS
    text_cutoff=min(start+25,search_cutoff) if colourful else search_cutoff
    text_deadline=text_cutoff+FINAL_CHECK_SECONDS
    passes=[(targeted_print,render_targeted,text_cutoff,text_deadline)]
    if colourful:
        passes.append((colour_print,render_colour,search_cutoff,deadline))

    search_expired=False
    confirmation_failure=None
    for search,confirm,cutoff,limit in passes:
        if time.monotonic()>=cutoff:
            search_expired=True
            continue
        proposed=search(image,metadata,cutoff)
        if proposed is None:
            search_expired=time.monotonic()>=cutoff
            continue
        result,decision,residual=confirm(image,proposed,metadata,limit)
        if decision.verdict=='GOOD':
            if confirm is render_colour or decision.basis=='gerichte trackregels':
                return (result,decision.angle,decision.basis,residual),None
            verified=verify_heading_render(image,result,decision,metadata,limit)
            if verified is not None:
                return verified,None
        if time.monotonic()>=limit:
            confirmation_failure='time ran out during the final check of the printed CD rows'
        elif confirmation_failure is None:
            confirmation_failure='the final print check could not confirm the CD angle'

    if confirmation_failure:
        return None,confirmation_failure
    if search_expired:
        return None,'time ran out while looking for matching printed CD rows'
    return None,'too few matching printed rows to confirm the CD angle'
