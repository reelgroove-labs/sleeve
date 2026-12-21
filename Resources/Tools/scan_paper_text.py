"""Check real glyph clearance against the uncut scan and the stored outline."""
from difflib import SequenceMatcher
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import cv2 as cv
import numpy as np

from scan_paper_border import SIDES

MIN_MM = .30
PAPER_ROOM_MM = .16
OCR = Path(__file__).with_name('sleeve_ocr_vision')


def glyph_pixels(gray, visible, box, ppm):
    """Measure the ink in a line, not the extra pixels in its OCR box."""
    x0,y0,x1,y1=box
    region=gray[y0:y1,x0:x1]
    use=visible[y0:y1,x0:x1]
    if min(region.shape,default=0)<5 or not use.any():
        return None
    ink=cv.threshold(region,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU)[1]>0
    if ink[use].mean()>.5:
        ink=~ink
    _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(ink & use))
    good=((stats[:,cv.CC_STAT_AREA]>=max(6,.015*ppm**2))
          & (stats[:,cv.CC_STAT_WIDTH]>=2) & (stats[:,cv.CC_STAT_HEIGHT]>=3)
          & (stats[:,cv.CC_STAT_AREA] <= .42*region.size)
          & (stats[:,cv.CC_STAT_WIDTH] <= max(2.4*region.shape[0],.38*region.shape[1])))
    good[0]=False
    if good.sum()<3:
        return None
    y,x=np.nonzero(good[labels])
    return y+y0,x+x0,labels[y,x]


def unrotate(y, x, turn, height, width):
    return ((y,x),(x,width-1-y),(height-1-y,width-1-x),(height-1-x,y))[turn]


def signed_bands(mask, width):
    """A narrow band on both sides of the actual cut, including concave edges."""
    front=cv.distanceTransform(np.pad(np.uint8(mask),1),cv.DIST_L2,cv.DIST_MASK_3)[1:-1,1:-1]
    back=cv.distanceTransform(np.uint8(~mask),cv.DIST_L2,cv.DIST_MASK_3)
    return ((front>0)&(front<=width))|((back>0)&(back<=width))


def edge_mark(side, text, distances, x, y, ppm, *, reach, outside_limit):
    near=(distances<=reach*ppm)&(distances>=-outside_limit*ppm)
    if near.sum()<max(4,round(.10*ppm)):
        return None
    hits=np.column_stack((x,y))[near]
    distances=distances[near]
    nearest=np.argsort(distances)[min(len(distances)-1,round(.12*(len(distances)-1)))]
    gap=float(distances[nearest])/ppm
    tangential=hits[:,0 if side%2==0 else 1]
    return dict(side=SIDES[side],span_px=[int(tangential.min()),int(tangential.max())],
                gap_mm=round(gap,3), point_px=hits[nearest].tolist(),text=text)


def find_marks(gray, visible, outline, ppm, ocr, deadline, *, source=False, excluded=()):
    height,width=outline.shape
    reach=.48 if source else MIN_MM
    band=signed_bands(outline,max(6,round((reach+.12)*ppm)))
    sides=[np.rot90(outline,turn).argmax(axis=0) for turn in range(4)]
    found=[]
    readable=0
    failed=0
    with TemporaryDirectory(prefix='sleeve-paper-ocr-') as folder:
        path=Path(folder)/'print.png'
        for turn in range(4):
            if deadline-time.monotonic()<.35:
                failed+=4-turn
                break
            view=np.rot90(gray,turn)
            visible_turn=np.rot90(visible,turn)
            nearby=np.rot90(band,turn)
            h,w=view.shape
            if not cv.imwrite(str(path),view,[cv.IMWRITE_PNG_COMPRESSION,1]):
                failed+=1
                continue
            try:
                timeout=min(2.8,max(.2,deadline-time.monotonic()))
                rows=subprocess.run([str(ocr),str(path),'--fast-boxes'],capture_output=True,
                                    text=True,timeout=timeout,check=True).stdout.splitlines()
            except (OSError,subprocess.SubprocessError):
                failed+=1
                continue
            for row in rows:
                try:
                    confidence,text,quad=row.split('\t',2)
                    if float(confidence)<.48 or sum(c.isalnum() for c in text)<4:
                        continue
                    corners=np.float32([p.split(',') for p in quad.split(';')])
                except ValueError:
                    continue
                if corners.shape!=(4,2) or not np.isfinite(corners).all():
                    continue
                corners[:,0]*=w
                corners[:,1]=(1-corners[:,1])*h
                x0,y0=np.maximum(0,np.floor(corners.min(axis=0)).astype(int)-2)
                x1,y1=np.minimum([w,h],np.ceil(corners.max(axis=0)).astype(int)+2)
                readable+=1
                if not nearby[y0:y1,x0:x1].any():
                    continue
                pixels=glyph_pixels(view,visible_turn,(x0,y0,x1,y1),ppm)
                if pixels is None:
                    continue
                local_y,local_x,components=pixels
                y,x=unrotate(local_y,local_x,turn,height,width)
                inside=outline[y,x]
                if source and inside.mean()<.58:
                    # Text on an adjacent flap or a scanner annotation is not
                    # evidence to move the edge of this paper panel.
                    continue
                if source and not inside.all():
                    # The outside ink must be a continuation of a real stroke
                    # in the exported panel. Loose backing texture can also
                    # be inside a slightly oversized OCR box.
                    inside_counts=np.bincount(components[inside],minlength=int(components.max())+1)
                    keep=inside|(inside_counts[components]>=max(6,round(.21*ppm)))
                    x,y=x[keep],y[keep]
                distances=(y-sides[0][x],width-1-x-sides[1][y],
                           height-1-y-sides[2][width-1-x],x-sides[3][height-1-y])
                for side,values in enumerate(distances):
                    if SIDES[side] in excluded:
                        continue
                    mark=edge_mark(side,text,values,x,y,ppm,reach=reach,outside_limit=.75 if source else 0.)
                    if mark is not None:
                        found.append(mark)
    return found,readable,failed


def grey_export(image):
    alpha=image[:,:,3].astype('float32')/255
    grey=cv.cvtColor(image[:,:,:3],cv.COLOR_BGR2GRAY)
    return np.uint8(np.rint(grey*alpha+236*(1-alpha)))


def normalize(text):
    return ''.join(char.casefold() for char in text if char.isalnum())


def overlaps(a,b,slack):
    return a[0]<=b[1]+slack and b[0]<=a[1]+slack


def combine_marks(output, source, ppm, pad):
    for mark in source:
        mark['span_px']=[int(x)-pad for x in mark['span_px']]
        mark['point_px']=[int(v)-pad for v in mark['point_px']]
    checked=[]
    for mark in sorted(output,key=lambda m:m['gap_mm']):
        span=mark['span_px']
        side=mark['side']
        if any(m['side']==side and overlaps(m['span_px'],span,.85*ppm) for m in checked):
            continue
        matching=[m for m in source if m['side']==side and overlaps(m['span_px'],span,1.35*ppm)
                  and SequenceMatcher(None,normalize(mark['text']),normalize(m['text'])).ratio()>=.42]
        if matching:
            raw=min(matching,key=lambda m:m['gap_mm'])
            mark['source_glyph_gap_mm']=raw['gap_mm']
            mark['kind']='possible_clipped_print' if raw['gap_mm']<-.09 else 'tight_margin'
            mark['source_point_px']=raw['point_px']
        else:
            mark['kind']='tight_margin'
        checked.append(mark)
    # Do not infer truncated text from an unmatched OCR line in scanner
    # surround, a seam, or a differently oriented line on a neighboring panel.
    return checked


def side_changes(image, edges, source, marks, ppm, excluded):
    from scan_paper_border_review import assessment, extend_outline, paper_room
    before=assessment(edges,ppm,excluded)
    types={(f['side'],f['kind']) for f in before['findings'] if not f.get('within_tolerance')}
    for side in sorted({m['side'] for m in marks},key=lambda s:min(m['gap_mm'] for m in marks if m['side']==s)):
        turn=SIDES.index(side)
        try:
            support=paper_room(edges[turn],image,source,turn,ppm)
        except (ImportError,ValueError,cv.error):
            continue
        if support is None:
            continue
        line,room=support
        relevant=[m for m in marks if m['side']==side]
        gap=min(min(m['gap_mm'],m.get('source_glyph_gap_mm',m['gap_mm'])) for m in relevant)
        reserve=(MIN_MM+.075-gap)*ppm
        outward=min(reserve,np.quantile(room,.04)-PAPER_ROOM_MM*ppm,.43*ppm)
        if outward<max(2,.095*ppm):
            continue
        expanded=extend_outline(image,source,line-outward,turn)
        if expanded is not None:
            fixed,origin=expanded
            yield fixed,origin,side,round(float(outward)/ppm,3),types


def clearance_at_ink(mask, findings, side, origin, ppm):
    """Measure the same ink after translating to the new PNG's coordinates."""
    turn=SIDES.index(side)
    h,w=mask.shape
    view=np.rot90(mask,turn)
    clearance=[]
    for mark in findings:
        if mark['side']!=side:
            continue
        point=mark.get('source_point_px') if mark['kind']=='possible_clipped_print' else mark['point_px']
        if point is None:
            continue
        x,y=np.asarray(point)+origin
        if not (0<=x<w and 0<=y<h and mask[y,x]):
            return None
        depth,column=((y,x),(w-1-x,y),(h-1-y,w-1-x),(x,h-1-y))[turn]
        clearance.append((depth-int(view[:,column].argmax()))/ppm)
    return min(clearance) if clearance else None


def verify_text_margin(path, scans, dpi, *, excluded=(), allow_repair=True, ocr=OCR):
    from scan_paper_border_review import assessment, observations, save
    ppm=(dpi or 0.)/25.4
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (image is None or image.ndim!=3 or image.shape[2] not in (3,4)
            or image.dtype not in (np.uint8,np.uint16) or not 5<=ppm<=78 or not Path(ocr).is_file()):
        return dict(status='unmeasured',findings=[])
    repair_ok=allow_repair and image.dtype==np.uint8 and image.shape[0]*image.shape[1]<=35_000_000
    if image.dtype==np.uint16:
        image=np.uint8(image>>8)
    opaque=image.shape[2]==3
    if opaque:
        image=cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    mask=image[:,:,3]>=128
    deadline=time.monotonic()+15.
    output,lines,failed=find_marks(grey_export(image),mask,mask,ppm,ocr,deadline,excluded=excluded)
    scans=tuple(dict.fromkeys(scans))
    raw_marks=[]
    source_lines=0
    source_failed=0
    # Source OCR is only used to corroborate a close glyph found in the PNG.
    # A line that exists only on an adjacent panel or on the scanner cannot
    # justify changing this export.
    edges,data=observations(image,scans,ppm,revision=True) if output and len(scans)==1 else (None,None)
    pad=0
    if data is not None:
        raw,covered,pad=data
        source_outline=np.pad(mask,pad)
        raw_marks,source_lines,source_failed=find_marks(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),covered,
                                                        source_outline,ppm,ocr,deadline,source=True,excluded=excluded)
    findings=combine_marks(output,raw_marks,ppm,pad)
    report=dict(status='doubt' if findings else ('checked' if lines or source_lines else 'unmeasured'),
                findings=findings,recognized_export_regions=lines,recognized_source_regions=source_lines,
                unread_rotations=failed+source_failed)
    if not findings or not repair_ok or data is None or time.monotonic()>=deadline:
        return report
    if not any('source_glyph_gap_mm' in mark for mark in findings):
        return report
    for fixed,origin,side,shift,previous_types in side_changes(image,edges,data,findings,ppm,excluded):
        if not any(m['side']==side and 'source_glyph_gap_mm' in m for m in findings):
            continue
        measures,_=observations(fixed,scans,ppm)
        if measures is None:
            continue
        edge_check=assessment(measures,ppm,excluded)
        if any(not f.get('within_tolerance') and (f['side'],f['kind']) not in previous_types
               for f in edge_check['findings']):
            continue
        if any(f['side']==side and f['kind']=='retained_backing' and f['depth_mm']>=.18
               for f in edge_check['findings']):
            continue
        new_mask=fixed[:,:,3]>=128
        observed,_,failures=find_marks(grey_export(fixed),new_mask,new_mask,ppm,ocr,time.monotonic()+8.,excluded=excluded)
        final=combine_marks(observed,[],ppm,0)
        old_gap=min(m['gap_mm'] for m in findings if m['side']==side)
        verified_gap=clearance_at_ink(new_mask,findings,side,origin,ppm)
        if verified_gap is None:
            continue
        new_gap=min((m['gap_mm'] for m in final if m['side']==side),default=verified_gap)
        new_gap=min(new_gap,verified_gap)
        if failures or new_gap<old_gap+.065:
            continue
        unaffected=[m for m in findings if m['side']!=side]
        if any(not any(m['side']==n['side'] for m in unaffected) for n in final if n['side']!=side):
            continue
        save(Path(path),fixed,opaque)
        remaining=unaffected+[m for m in final if m['side']==side]
        if not any(m['side']==side for m in remaining) and new_gap<MIN_MM:
            closest=min((m for m in findings if m['side']==side),key=lambda m:m['gap_mm'])
            remaining.append(dict(closest,gap_mm=round(new_gap,3),kind='tight_margin'))
        report.update(status='doubt' if remaining else 'checked',findings=remaining,
                      repaired=dict(side=side,restored_mm=shift,previous_gap_mm=old_gap,current_gap_at_least_mm=round(new_gap,3)),
                      size_mm=[round(pixels/ppm,1) for pixels in fixed.shape[1::-1]], border_after=edge_check)
        return report
    return report
