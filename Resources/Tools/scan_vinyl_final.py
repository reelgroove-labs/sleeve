"""Last pass over encoded vinyl outputs, after sizing, colour and registration."""
from pathlib import Path
import os
import tempfile
import numpy as np
import cv2 as cv
from PIL import Image

SIDES=('top','right','bottom','left')


def longest(mask, circular=False):
    if circular:
        mask=np.tile(mask,2)
    endpoints=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return max((int(b-a) for a,b in endpoints.reshape(-1,2)),default=0)


def label_outline_issue(alpha, item, ppm, audit):
    """Measure a loose label on its own axes. The print and spindle can be eccentric."""
    outlines = cv.findContours(np.uint8(alpha >= 128), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    border = max(outlines, key=cv.contourArea, default=None)
    if border is None or len(border) < 5:
        return 'The saved label has no measurable outside edge.'
    centre, axes, angle = cv.fitEllipse(border)
    if min(axes) <= 0:
        return 'The saved label has no measurable outside edge.'
    # A merged side may have an enlarged paper rim. Its ellipse describes that
    # rendering, whereas diameter_mm already undoes the enlargement for export.
    # Compare mean diameters, allowing some eccentricity and removal of shadow.
    original = item.get('source_label_ellipse')
    expected = item.get('diameter_mm')
    if not expected and original and len(original) == 5:
        expected = sum(original[2:4]) / (2 * ppm)
    if expected:
        change = abs(sum(axes)/2 - float(expected)*ppm)
        audit['label_diameter_change_mm'] = round(change / ppm, 3)
        if change > max(4, .55*ppm):
            return 'The saved label outline differs from the original label scan.'
    # Long arcs outside a centred reference circle can be completely smooth.
    # A local inward dent instead departs from the neighbouring contour's hull.
    defects = cv.convexityDefects(border, cv.convexHull(border, returnPoints=False))
    depth = float(defects[:,0,3].max())/256 if defects is not None else 0.
    audit['label_dent_px'] = round(depth, 2)
    if depth > max(2, .20*ppm):
        return 'The saved label has a local indentation. Check the original label.'
    # A straight truncation is convex, so also check the fitted contour.
    u,v = (border[:,0]-centre).T
    c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
    radial = np.hypot((u*c+v*s)*2/axes[0], (v*c-u*s)*2/axes[1])
    if longest((1-radial)*min(axes)/2 > max(3, .50*ppm), True) > max(5, ppm):
        return 'Part of the label perimeter is cut short. Check the original label.'
    return None


def circle_checks(im, item, ppm, audit):
    if 'A' not in im.getbands():
        return 'The saved circular image has no transparency.'
    # One sample per pixel around the outside. Ignore single antialias pixels.
    h,w=im.height,im.width
    a=np.asarray(im.getchannel('A'))
    radius=min(h,w)/2
    angles=np.arange(round(2*np.pi*radius))/radius
    u,v=np.cos(angles),np.sin(angles)
    margin=max(3,round(.3*ppm))
    def ring(r):
        return a[np.rint((h-1)/2+v*r).astype(int),np.rint((w-1)/2+u*r).astype(int)]
    bad=longest(ring(radius-margin)<128,True)
    audit.update(perimeter_samples=len(u),inward_gap_px=bad)
    if item['part'].startswith('label'):
        issue = label_outline_issue(a, item, ppm, audit)
        if issue:
            return issue
    if item['part'].startswith('side'):
        if abs(w-h)>max(4,.3*ppm) or bad>ppm:
            return 'The exported record has a gap or an uneven outside edge.'
        from scan_facts import report_vinyl_edge_tone
        check={}
        report_vinyl_edge_tone(check,np.asarray(im),ppm,True)
        if check.get('why'):
            from scan_rim import confirm_source_rim_tone
            import re
            angles=[int(a) for a in re.findall(r'(\d+)°',check['why'][0])]
            evidence=confirm_source_rim_tone(np.asarray(im)[:,:,[2,1,0,3]],
                                             item.get('scans',[]),ppm*25.4,angles)
            if not angles or not set(angles).issubset(evidence):
                return check['why'][0]
            audit['original_rim_tone']=evidence
    # Check shape independently of area: a notch on one side and
    # a bump on the opposite side can have exactly the same diameter.
    d=round(7*ppm)
    roi=a[h//2-d:h//2+d+1,w//2-d:w//2+d+1]
    if min(roi.shape)<2*d+1:
        return 'The file is too small to measure the opening.'
    _,labels,stats,centres=cv.connectedComponentsWithStats(np.uint8(roi<128))
    n=labels[d,d]
    if not n:
        return 'The saved centre hole is closed.'
    x,y,bw,bh,area=stats[n]
    if min(x,y)<=0 or max(x+bw,y+bh)>=len(roi):
        return 'The centre hole is not enclosed.'
    cx,cy=centres[n]
    r=np.sqrt(area/np.pi)
    audit['opening_mm']=round(float(2*r/ppm),3)
    if not 6.3<=2*r/ppm<=8.6:
        return 'The saved centre opening is outside the expected size range.'
    contour=cv.findContours(np.uint8(labels==n),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0][0][:,0]
    distances=np.linalg.norm(contour-[cx,cy],axis=1)
    irregular=longest(abs(distances-r)>max(2,.13*ppm),True)
    audit['opening_irregular_px']=irregular
    if irregular>max(5,.5*ppm):
        return 'The saved centre opening has an uneven edge. Check the original label.'
    source=item.get('vinyl_label_spindle') or {}
    diameter=source.get('diameter_mm')
    if not diameter and item.get('source_spindle'):
        diameter=2*item['source_spindle'][2]/ppm
    if diameter and abs(2*r/ppm-diameter)>max(.10,2/ppm):
        return 'The opening no longer matches the original label.'
    # Two masks can share the same erroneous short arc. Verify the paper
    # directly in the target TIFF, independent of the other PNG's diameter.
    native=item.get('source_spindle')
    if native and r/ppm<3.55 and item['part'].startswith('label'):
        from scan_facts_route import registered_outer_lip
        scans=item.get('scans') or []
        target=item.get('spindle_target')
        # Older single-scan results are unambiguous. Never guess from a
        # donor's basename when more than one scan was available.
        if not target and len(scans)==1:target=scans[0]
        src=next((p for p in scans if target and Path(p)==Path(target)),None)
        if scans and not src:
            return 'Cannot identify the original label scan for the centre opening.'
        if src:
            x0,y0=map(int,native[:2])
            pad=round(6*ppm)
            with Image.open(src) as raw:
                if min(x0,y0,raw.width-x0,raw.height-y0)>pad:
                    patch=np.asarray(raw.crop((x0-pad,y0-pad,x0+pad,y0+pad)).convert('RGB'))
                    fit=registered_outer_lip(patch,(native[0]-x0+pad,native[1]-y0+pad,r,0),ppm)
                    if fit:
                        audit['outer_lip_mm']=round(2*fit[2]/ppm,3)
                        return 'A larger paper opening is visible in the original label scan.'


def continuous_cast(rgb, local):
    """Allow a smooth change of lighting on the known backing, never a jump into ink."""
    lab = cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2LAB).astype(float)
    ref = cv.cvtColor(local[None].astype(np.uint8), cv.COLOR_RGB2LAB).astype(float)
    delta = lab-ref
    # In a reflection the backing gets brighter while its hue persists.
    # Require continuity *from outside* as well as an absolute colour limit.
    lighting = (delta[:,:,0] >= -18) & (delta[:,:,0] <= 45)
    tone = np.linalg.norm(delta[:,:,1:],axis=2) <= 10
    smooth = np.linalg.norm(np.diff(rgb,axis=0,prepend=rgb[:1]),axis=2) < 28
    return (np.linalg.norm(rgb-local,axis=2)<19) | (lighting & tone & smooth)


def corner_cast(im,item,ppm,turn,*,repair=False,target=None):
    """Distinguish a mixed scanner transition from a solid strip of backing."""
    from scan_vinyl_overlap import edge_mappings
    from scan_booklet_material import tile_key
    model=((item.get('paper_border_audit') or {}).get('rectification') if item.get('part')=='insert' else None)
    if model and repair:return  # A second trim would invalidate the source map.
    frames=model['frames'] if model else (item.get('booklet_source_frames') or {})
    if not frames:return
    w,h=im.size
    length,depth=round(3*ppm),round(.5*ppm)
    if min(w,h)<2*length:return
    bounds=[(0,0,length,depth),(w-depth,0,w,length),
            (w-length,h-depth,w,h),(0,h-length,depth,h)]
    tile=np.rot90(np.asarray(im.crop(bounds[turn]).convert('RGBA')),turn)
    r,g,b,a=tile.astype(float).transpose(2,0,1)
    violet=(b-r>=10)&(b-g>=17)&(r>g)&(g>105)&(b<247)&(a>=170)
    count=int(np.logical_and.accumulate(violet[:2].all(0)).sum())
    if count<.35*ppm or np.median(tile[-3:,:count,:3])<225:return
    width=min(count,round(2*ppm))
    zero=round(1.0*ppm)
    axis=edge_mappings(h,w)[turn]
    samples=[]
    confirmed=[]
    for name in item['scans']:
        frame=frames.get(tile_key(name,item['scans']))
        if frame is None:continue
        mapping=np.linalg.inv(frame)@axis@np.array([[1,0,0],[0,1,-zero],[0,0,1.]])
        raw=cv.imread(str(name),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:continue
        if model:
            from scan_booklet_rectify import rectified_band
            sample=rectified_band(raw,frame,axis,zero,depth,width,model)
            if sample is None or not sample[1].all():continue
            band=sample[0]
        else:
            band=cv.warpPerspective(raw,mapping,(width,depth+zero),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
        del raw
        if not band.all():continue
        rgb=band[:,:,::-1].astype(float)
        outer=np.median(rgb[:zero//2],axis=(0,1))
        if outer[2]-outer[0]<10 or outer[2]-outer[1]<17:return
        if np.median(np.abs(band[zero:,:,::-1].astype(float)-tile[:,:width,:3]))>12:return
        distance=np.linalg.norm(tile[:,:width,:3].astype(float)-outer,axis=2)
        samples.append(float(np.median(distance[0])))
        if repair:
            rr,gg,bb=rgb.transpose(2,0,1)
            outside=(bb-rr>=5)&(bb-gg>=10)&(rr>=gg)&(gg>105)&(bb<248)
            # A purple design can directly adjoin the backing. Check the
            # colour in each column of both files, stopping at the first
            # change of material. Dilation would cut into the first ink row.
            local=np.median(rgb[:zero//2],axis=0)
            outside&=continuous_cast(rgb,local)
            saved=tile[:,:width,:3].astype(float)
            match=continuous_cast(np.concatenate((rgb[zero-1:zero],saved)),local)[1:]
            match&=np.linalg.norm(saved-rgb[zero:],axis=2)<18
            match&=np.logical_and.accumulate(outside,axis=0)[zero:]
            confirmed.append(np.logical_and.accumulate(match,axis=0))
    if repair:
        if not confirmed or max(samples)>=42:return
        # Both masks must connect to the exterior in the original TIFF.
        # Never extrapolate through the neighbouring dark print or white paper.
        area=np.logical_and.accumulate((b-r>=5)&(b-g>=10)&(r>=g)&(g>105)&(b<248)&(a>=170),axis=0)
        if area[:,-1].any() or area[-1].any():return
        for match in confirmed:
            area[:,:width]&=match
        if width<length and (area[:,width-1]&area[:,width]).any():return
        area[:,width:]=False
        if area.sum()<.08*ppm**2:return
        result=np.array(im.convert('RGBA')) if target is None else target
        alpha=np.rot90(result,turn)[:depth,:length,3]
        alpha[area]=0
        return result
    if samples and max(samples)<42:
        return {'corner':('upper left','upper right','lower right','lower left')[turn],
                'strength':'solid' if max(samples)<14 else 'mixed',
                'depth_px':int(np.max(np.logical_and.accumulate(violet[:,:width],axis=0).sum(axis=0)))}


def residual_fold(im, ppm):
    """Check the saved jacket itself, even when registration or trimming failed."""
    width,height=im.size
    if ppm<10 or min(width,height)<200*ppm:
        return
    depth=round(2.7*ppm)
    reach=round(1.8*ppm)
    for n,box in enumerate(((0,0,width,depth),(width-depth,0,width,height),
                            (0,height-depth,width,height),(0,0,depth,height))):
        strip=np.rot90(np.asarray(im.crop(box).convert('RGBA')),n)
        if np.mean(strip[:,:,3]>225)<.98:
            continue
        lum=cv.cvtColor(strip,cv.COLOR_RGBA2GRAY)
        base=np.median(lum[reach:],axis=0)
        if np.percentile(base,99)>48 or np.percentile(np.ptp(strip[:,:,:3],axis=2),99)>45:
            continue
        # A wandering bright ridge running along a quiet dark edge. A printed
        # rule at a constant distance or a short scratch is insufficient.
        light=cv.blur(lum,(round(.4*ppm),1))[:reach]-base
        peak=light.max(axis=0)
        if np.mean(peak>12)<.94 or np.mean(peak>65)<.22:
            continue
        end=np.max((light>16)*np.arange(1,reach+1)[:,None],axis=0)
        if np.ptp(np.percentile(end,[10,90]))>.36*ppm and np.median(end)>.3*ppm:
            return SIDES[n]


def barcode_checks(im,item,ppm,audit):
    """Revisit only digit fields where the scan showed ink crossing the cut."""
    fields=item.get('vinyl_barcode_fields')
    if not fields:return
    from scan_vinyl_jacket import barcode_profile
    rotation=(item.get('upright') or {}).get('rotate_clockwise')
    if rotation is None:rotation=(item.get('decision') or {}).get('rotate') or 0
    turn=round(rotation/90)
    if abs(rotation-90*turn)>.01:
        return 'The barcode margin could not be located after rotation.'
    w,h=im.size
    depth=round(6*ppm)
    boxes=((0,0,w,depth),(w-depth,0,w,h),(0,h-depth,w,h),(0,0,depth,h))
    for source_side,field in fields.items():
        n=(SIDES.index(source_side)+turn)%4
        side=SIDES[n]
        if field.get('unresolved'):
            return f'Check the {side} barcode. The cut crosses print and the scan does not show enough clear margin for safe recovery.'
        strip=np.rot90(np.asarray(im.crop(boxes[n]).convert('RGBA')),n)
        a,b=(round(x*strip.shape[1]) for x in field['span'])
        region=strip[:,a:b]
        if b<=a or np.any(region[:round(3*ppm),:,3]<250):
            return f'Check the {side} barcode. The digit area is incomplete in the saved PNG.'
        gray=cv.cvtColor(region,cv.COLOR_RGBA2GRAY)
        dark=(gray<100).mean(axis=1)
        white=(gray>195).mean(axis=1)
        # A requested extension is not proof: the warp can fall back to
        # the original rectangle, and a later trim can move the cut again.
        ink=np.flatnonzero((dark>=.025)&(white>=.32))
        gap=int(ink[0]) if len(ink) else None
        audit.setdefault('barcode_margin_px',{})[side]=gap
        if gap is None:
            return f'Check the {side} barcode. The source digits could not be confirmed in the saved PNG.'
        quiet=(dark[:gap]<.008)&(white[:gap]>.93)
        if longest(quiet)<max(2,round(.10*ppm)):
            return f'Check the {side} barcode. The scan shows print beyond the proposed cut and the saved digits have no confirmed clear margin.'
        # A later cut can remove the entire number, leaving clean paper and
        # the bars. Compare the printed rows themselves, allowing a small
        # alignment error from perspective resampling at the first ink row.
        source=np.asarray(field.get('ink_profile',[]),dtype=float)/255
        if source.ndim!=2 or source.shape[1]!=2 or not len(source):
            return f'Check the {side} barcode. The source digit profile is unavailable.'
        tolerance=max(1,round(.10*ppm))
        for start in range(max(0,gap-tolerance),gap+tolerance+1):
            end=start+len(source)
            if end>len(region) or np.any(region[start:end,:,3]<250):
                continue
            observed=barcode_profile(gray[start:end])
            if np.max(np.mean(np.abs(observed-source),axis=0))<=.04:
                break
        else:
            return f'Check the {side} barcode. The saved print does not match the source digits.'


def paper_checks(im,item,ppm,audit,*,repairs=None):
    if item['part'] in ('front','back'):
        warning=barcode_checks(im,item,ppm,audit)
        if warning:return warning
        side=residual_fold(im,ppm)
        if side:
            audit['possible_fold']=side
            return 'Check the '+side+' edge. A possible fold reflection remains in the saved jacket.'
    if item['part']=='insert':
        up=item.get('upright') or {}
        review=item.get('paper_border_audit') or {}
        from scan_booklet_export import inspect
        scans=item.get('scans') or []
        if not scans or any(not Path(p).is_file() for p in scans):
            return 'The original booklet scans are missing. Cannot check the saved edges.'
        audit.update(orientation=up.get('rotate_clockwise'),source_check=review.get('status'))
        uncertain=up.get('verdict')!='GOOD' or up.get('rotate_clockwise') not in (0,90,180,270)
        unresolved=(review.get('status')!='verified' or review.get('reason') or review.get('unmeasured')
                    or any(not f.get('within_tolerance') for f in review.get('findings',[])))
        warning,change=inspect(im,item,ppm,audit,repair=repairs is not None and not uncertain and not unresolved)
        if uncertain or unresolved:
            notes=[]
            if uncertain: notes.append('The reading direction of the booklet is still uncertain.')
            if unresolved: notes.append('The saved booklet still has an unresolved source edge.')
            if warning: notes.append(warning)
            return ' '.join(notes)
        if warning:
            if change is not None:
                # The mixed-colour corner probe needs the original tip. A
                # partial mask from the other side would hide its first row.
                # Measure both on the same input, then verify the saved union.
                for turn in range(4):
                    cast=corner_cast(im,item,ppm,turn)
                    if cast and (cast['strength']=='solid' or cast['depth_px']>=.25*ppm):
                        corner_cast(im,item,ppm,turn,repair=True,target=change)
                repairs.append(change)
            return warning
    # Only flag clear backing that runs into a white margin from the outside.
    # An isolated coloured printed element is not enough.
    depth=round(.9*ppm)
    spans={}
    for n,side in enumerate(SIDES):
        w,h=im.size
        bounds=[(0,0,w,depth),(w-depth,0,w,h),(0,h-depth,w,h),(0,0,depth,h)][n]
        z=np.rot90(np.asarray(im.crop(bounds).convert('RGBA')),n).astype(np.int16)
        if min(z.shape[:2])<4:continue
        r,g,b,a=z.transpose(2,0,1)
        violet=(b-r>=10)&(b-g>=17)&(r>g)&(g>105)&(b<247)
        yellow=(r-b>33)&(g-b>26)&(g>150)&(abs(r-g)<45)
        paper=(z[-3:,:,:3].min(axis=(0,2))>221)
        visible=(a[:2]>170).all(axis=0)
        run=longest(((violet|yellow)[:2].all(axis=0))&visible&paper)
        spans[side]=run
    audit['possible_backing_px']=spans
    if not spans or max(spans.values())<.35*ppm:
        return
    if item['part']=='insert':
        for n,side in enumerate(SIDES):
            if spans.get(side,0)<.35*ppm:continue
            cast=corner_cast(im,item,ppm,n)
            if cast:
                audit['corner_cast']=cast
                if cast['strength']=='solid' or cast['depth_px']>=.25*ppm:
                    return 'Scanner backing remains at the '+cast['corner']+' corner.'
    # Confirm that this is the scanner's actual background colour.
    for source in item.get('scans',[]):
        with Image.open(source) as raw:
            thumb=np.asarray(raw.convert('RGB').resize((160,160))).astype(float)
        exterior=np.vstack([np.rot90(thumb,i)[:5].reshape(-1,3) for i in range(4)])
        tone=np.median(exterior,axis=0)
        if np.ptp(tone)<14 or np.mean(np.linalg.norm(exterior-tone,axis=1)<17)<.4:
            continue
        for n,side in enumerate(SIDES):
            if spans.get(side,0)<.35*ppm:continue
            w,h=im.size
            box=[(0,0,w,depth),(w-depth,0,w,h),(0,h-depth,w,h),(0,0,depth,h)][n]
            z=np.rot90(np.asarray(im.crop(box).convert('RGBA')),n)
            match=(np.linalg.norm(z[:2,:,:3]-tone,axis=2)<19)&(z[:2,:,3]>170)
            if longest(match.all(0)&(z[-3:,:,:3].min(axis=(0,2))>221))>=.35*ppm:
                return 'Scanner backing remains at the '+side+' edge of the saved sheet.'


def sticker_check(im,item,ppm,audit,repair):
    rgba=np.array(im.convert('RGBA'))
    visible=rgba[:,:,3]>=128
    contours=cv.findContours(visible.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
    if not contours:return 'No visible sticker remains.',None
    audit['perimeter_samples']=sum(map(len,contours))
    if sum(cv.contourArea(c)>ppm*ppm for c in contours)>1:
        return 'The sticker outline contains separate pieces.',None
    if not str(item.get('shape','')).startswith('rectangle') or min(visible.shape)<12*ppm:
        return None,None
    # Rounded stickers: determine the shoulder from the actual alpha contour.
    offsets=[]
    for n in range(4):
        top=np.rot90(visible,n)
        row=top[np.argmax(top.any(1))]
        offsets.extend([np.argmax(row),np.argmax(row[::-1])])
    radius=float(np.median(offsets))
    audit['shoulder_px']=radius
    if not .6*ppm<=radius<min(visible.shape)/5 or np.ptp(offsets)>max(.6*ppm,radius*.35):
        return None,None
    from scan_sticker import trim_white_fringe
    mask=rgba[:,:,3].copy()
    if not trim_white_fringe(rgba[:,:,:3],mask,radius,ppm):
        return None,None
    changed=mask<rgba[:,:,3]
    # Require the light exterior in the raw scan as well as a white
    # fringe in the actual PNG. Never discard dark printed pixels.
    if not item.get('scans'):return None,None
    with Image.open(item['scans'][0]) as raw:
        thumb=np.asarray(raw.convert('RGB').resize((160,160)))
    edges=np.vstack([np.rot90(thumb,i)[:4].reshape(-1,3) for i in range(4)])
    if np.mean(edges.min(axis=1)>175)<.65:return None,None
    if not repair:
        return 'Check the light edge of the sticker against the scan.',None
    # The cropper allows a one-pixel safety margin. At export keep that
    # pixel if it contains ink. Only remove neutral backing connected to
    # the exterior, with uninterrupted stock immediately behind it.
    rgb=rgba[:,:,:3]
    pale=(rgb.min(axis=2)>175)&(np.ptp(rgb,axis=2)<28)
    outside=cv.dilate(np.uint8(~visible),np.ones((3,3),'uint8'),
                      borderType=cv.BORDER_CONSTANT,borderValue=1)>0
    candidate=changed & pale & visible
    count,labels=cv.connectedComponents(candidate.astype('uint8'))
    attached=np.unique(labels[outside & candidate])
    if not len(attached) or count>12:
        return 'Check the light edge of the sticker against the scan.',None
    remove=np.isin(labels,attached)
    # Reject a partial straight trim that would leave a notch.
    for n in range(4):
        view=np.rot90(remove,n)
        depth=view[:round(.25*ppm),round(radius):-round(radius)].sum(0)
        if depth.any() and (depth.min()==0 or np.ptp(depth)>1):
            return 'Check the light edge of the sticker against the scan.',None
    rgba[:,:,3][remove]=0
    return None,rgba


def clean_opening(im,item,ppm):
    """Remove only isolated opaque islands entirely inside a confirmed hole."""
    source=item.get('vinyl_label_spindle') or {}
    native=item.get('source_spindle')
    diameter=source.get('diameter_mm') or (2*native[2]/ppm if native else None)
    if not diameter or not 6.4<=diameter<=8.4 or 'A' not in im.getbands():
        return None
    d=round(7*ppm)
    x,y=im.width//2-d,im.height//2-d
    if min(x,y)<=0:return None
    alpha=np.asarray(im.crop((x,y,x+2*d+1,y+2*d+1)).getchannel('A'))
    _,labels,stats,centres=cv.connectedComponentsWithStats(np.uint8(alpha<128))
    if len(stats)<2:return None
    hole=1+int(np.argmax(stats[1:,cv.CC_STAT_AREA]))
    left,top,w,h,area=stats[hole]
    if min(left,top)<=0 or max(left+w,top+h)>=len(alpha):return None
    if abs(2*np.sqrt(area/np.pi)/ppm-diameter)>.10:return None
    _,fg,areas,_=cv.connectedComponentsWithStats(np.uint8(alpha>=128))
    if len(areas)<=2:return None
    cx,cy=centres[hole]
    yy,xx=np.indices(alpha.shape)
    core=np.hypot(xx-cx,yy-cy)<(diameter/2-.24)*ppm
    islands=np.flatnonzero((areas[:,cv.CC_STAT_AREA]<.12*ppm**2))
    islands=islands[islands!=0]
    if not len(islands):return None
    mask=np.isin(fg,islands)
    if not mask.any() or mask.sum()>.15*ppm**2 or np.any(mask & ~core):return None
    result=np.array(im.convert('RGBA'))
    result[y:y+len(alpha),x:x+len(alpha),3][mask]=0
    return result


def confirmed_corners(im,item,ppm):
    """A second attempt confined to corners that join the outside in the TIFF."""
    from scan_paper_registration import register_paper
    from scan_vinyl_overlap import edge_mappings,native_strip
    from scan_jacket_margin import backing,corner_mattes
    if len(item.get('scans',[]))<2:return None
    image=cv.cvtColor(np.asarray(im.convert('RGB')),cv.COLOR_RGB2BGR)
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    support=np.ones(gray.shape,bool)
    tones=[]; exterior=[[] for _ in SIDES]
    for path in dict.fromkeys(item['scans']):
        raw=cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:return None
        tone=backing(raw)
        if tone is None:continue
        mapping=register_paper(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),gray,support,vinyl_tile=True)
        if mapping is None:continue
        tones.append(tone)
        for turn,axis in enumerate(edge_mappings(*gray.shape)):
            z=round(1.6*ppm)
            edge=native_strip(raw,np.linalg.inv(mapping)@axis,round(2.7*ppm)+1,round(9*ppm),z)
            if edge is not None:exterior[turn].append((*edge,z))
    mattes=corner_mattes(image,tones,exterior,ppm)
    if not mattes:return None
    result=np.array(im.convert('RGBA'))
    for turn,mask in mattes:
        alpha=np.rot90(result,turn)[:len(mask),:len(mask),3]
        np.minimum(alpha,mask,out=alpha)
    return result


def audit_export(item):
    part=item.get('part','')
    if (part not in ('front','back','insert','sticker','sidea','sideb','sidec','sided',
                     'labela','labelb','labelc','labeld') or not item.get('path')
            or item.get('partial') or item.get('panels')
            or (item.get('decision') or {}).get('crop') in ('keep','square')
            or item.get('verdict') not in ('GOOD','DOUBT')):
        return
    path=Path(item['path'])
    audit=item['vinyl_export_check']={'status':'pending'}
    dpi=float(item.get('dpi') or 0)
    if not np.isfinite(dpi) or dpi<=0:
        audit['status']='unmeasured'
        return 'Missing resolution for the final vinyl check.'
    ppm=dpi/25.4
    # Choosing the reading direction does not approve the crop. Audit
    # these exports without silently changing a user-directed result.
    may_repair=item['verdict']=='GOOD' and not item.get('decision')
    with Image.open(path) as im:
        im.load()
        candidate=None
        if part.startswith(('side','label')):
            warning=circle_checks(im,item,ppm,audit)
            if may_repair:
                candidate=clean_opening(im,item,ppm)
                repair='isolated residue inside source-confirmed opening'
        elif part=='sticker':
            warning,candidate=sticker_check(im,item,ppm,audit,may_repair)
            repair='verified white fringe'
        else:
            repairs=[]
            warning=paper_checks(im,item,ppm,audit,repairs=repairs if may_repair else None)
            if warning and warning.startswith('Scanner backing') and may_repair:
                cast=audit.get('corner_cast')
                if repairs:
                    candidate=repairs.pop()
                elif cast:
                    turn=('upper left','upper right','lower right','lower left').index(cast['corner'])
                    candidate=corner_cast(im,item,ppm,turn,repair=True)
                elif part!='insert':
                    candidate=confirmed_corners(im,item,ppm)
                repair=('registered scanner backing on booklet edge' if audit.get('registered_backing_px')
                        else 'registered scanner backing at corner')
        if candidate is not None:
            from scan_paper_border_review import save
            import shutil
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                temp=Path(folder)/path.name
                shutil.copyfile(path,temp)
                save(temp,cv.cvtColor(candidate,cv.COLOR_RGBA2BGRA),opaque=False)
                # The candidate is a different file. Its observations must
                # never overwrite those of the original unless it replaces it.
                review={}
                with Image.open(temp) as checked:
                    if checked.size!=im.size or not np.array_equal(np.asarray(checked),candidate):
                        rejection='The saved PNG differs from the checked repair.'
                    elif part=='sticker':
                        rejection,_=sticker_check(checked,item,ppm,review,False)
                    elif part.startswith(('side','label')):
                        rejection=circle_checks(checked,item,ppm,review)
                    else:
                        rejection=paper_checks(checked,item,ppm,review)
                if rejection:
                    audit['repair_rejected']=rejection
                    warning=warning or 'Original PNG kept. Proposed repair failed review: '+rejection
                else:
                    os.replace(temp,path)
                    warning=None
                    audit.clear()
                    audit.update(review)
                    audit['repair']=repair
    audit['status']='review' if warning else 'checked'
    return warning
