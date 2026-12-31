"""Check vinyl jacket cuts against the printed face on the original tiles."""

import cv2 as cv
import numpy as np

from scan_paper_border import SIDES

MAX_CORNER_REACH_MM = 1.5
MAX_CORNER_BACKING_DEPTH_MM = .80
MAX_CORNER_BACKING_AREA_MM2 = .70


def face_profiles(band, valid, outside, ppm, columns):
    """Find sharp entries into the same paper whose print continues in the PNG."""
    # The scanner's penumbra is broader than an edge. A second piece of
    # cardboard can be sharp too; prefer the transition into the local ink.
    lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
    smooth = cv.GaussianBlur(lab,(0,0),max(2.,.24*ppm),sigmaY=max(.6,.026*ppm))
    profile = smooth[:,columns]
    reference = np.median(profile[outside+round(.30*ppm):outside+round(.87*ppm)],axis=0)
    radius=max(1,round(.083*ppm))
    step = np.abs(profile[2*radius:]-profile[:-2*radius]).sum(axis=2)
    after = np.abs(profile[2*radius:]-reference).sum(axis=2)
    before = np.abs(profile[:-2*radius]-reference).sum(axis=2)
    score = step-.40*after
    peak = cv.dilate(score,np.ones((3,1),np.uint8))
    candidates = (score>=peak) & (score>=6.) & (before>=after*.90) & valid[columns]
    offsets=np.arange(radius,len(band)-radius)-outside
    step_scores=np.where(candidates,score,0)
    # A thin exposed paper fibre can remain sharp where the adjacent image
    # fades into the shadow. Its ridge locates the face in that short span.
    light=profile[:,:,0]
    ridge=light[radius:-radius]-np.maximum(light[:-2*radius],light[2*radius:])
    peak=cv.dilate(ridge,np.ones((3,1),np.uint8))
    fibre=(ridge>=peak)&(ridge>=4.)&valid[columns]
    fibre &= ((offsets>=-1.6*ppm)&(offsets<=-.18*ppm))[:,None]
    fibre_scores=np.where(fibre,2.4*ridge+6.,0.)
    return np.maximum(step_scores,fibre_scores),offsets


def physical_face(profiles, offsets, columns, length, ppm):
    """Corroborate a straight paper face across the length of an assembled jacket."""
    if len(columns)<20 or not np.any(profiles):
        return None
    step = max(1,round(.19*ppm))
    neighborhood = cv.dilate(profiles,np.ones((2*step+1,1),np.uint8))
    support = (neighborhood>0).mean(axis=1)
    weight = np.sqrt(np.minimum(neighborhood,42.)/42.).mean(axis=1)
    possible = (offsets>=-2.0*ppm)&(offsets<=.54*ppm)
    if not possible.any():
        return None
    top = int(np.argmax(np.where(possible & (support>=.54),weight,0.)))
    if support[top]<.54:
        return None
    native_strength=np.minimum(profiles,42.).mean(axis=1)
    near_peak=possible & (abs(offsets-offsets[top])<=step)
    top=int(np.argmax(np.where(near_peak,native_strength,0.)))
    reference = int(offsets[top])
    # If two distinct long lines have almost the same support, the physical
    # boundary is ambiguous. A second line nearer the page interior can be
    # print, but a second exterior line must still be considered.
    exterior = possible & (offsets<reference-.44*ppm)
    substantial = neighborhood>=np.maximum(18.,.60*neighborhood[top])
    competition = substantial[exterior].mean(axis=1).max(initial=0.)
    if competition>=max(.58,support[top]-.055):
        return None
    near = np.abs(offsets-reference)<=.28*ppm
    section = profiles[near]
    selected = np.argmax(section,axis=0)
    measured = offsets[near][selected].astype(float)
    valid = section[selected,np.arange(len(columns))]>0
    # Every fifth must contribute; a well-scanned corner cannot certify a
    # weak remainder of the same side.
    for first,last in zip(np.linspace(0,length,6)[:-1],np.linspace(0,length,6)[1:]):
        within = (columns>=first)&(columns<last)
        if within.sum()<8 or valid[within].mean()<.36:
            return None
    median = float(np.median(measured[valid]))
    # A legitimate small trim, measured from the face. Larger trims and
    # cuts outside the paper are still reviewed by the ordinary audit.
    if not -.78*ppm <= median <= -.20*ppm:
        return None
    valid &= (measured>=-.88*ppm)&(measured<=.025*ppm)
    far = offsets<reference-.44*ppm
    # Keep evidence for a genuine second sharp outline available for the
    # short, reflective gaps where the measured line may briefly vanish.
    competing = profiles[far].max(axis=0,initial=0.)
    collar = (offsets>=-.78*ppm)&(offsets<=.105*ppm)
    local = profiles[collar]
    local_index = np.argmax(local,axis=0)
    local_offset = offsets[collar][local_index].astype(float)
    local_strength = local[local_index,np.arange(len(columns))]
    return columns, measured, valid, competing, local_offset, local_strength


def near_shoulders(x, depth, valid, competing, local, strength, a, b, ppm):
    if b-a>3.1*ppm:
        return None
    lo=(x>=a-4.1*ppm)&(x<=a-.28*ppm)
    hi=(x>=b+.28*ppm)&(x<=b+4.1*ppm)
    between=(x>=a)&(x<=b)
    local_evidence=(strength>=19.)&(strength>=1.36*competing)
    if (lo.sum()<5 or hi.sum()<5 or valid[lo].mean()<.58 or valid[hi].mean()<.58
            or between.sum()<4 or local_evidence[between].mean()<.76):
        return None
    lhs=depth[lo&valid]
    rhs=depth[hi&valid]
    if abs(np.median(lhs)-np.median(rhs))>.22*ppm:
        return None
    return local[between&local_evidence]/ppm


def confirms_interval(line, finding, ppm):
    if line is None:
        return None
    x,depth,valid,competing,local,strength = line
    a,b = finding['span_px']
    # Small corner marks still require samples on the marked part; they
    # cannot be cleared based only on the middle of the side.
    within=(x>=a-.14*ppm)&(x<=b+.14*ppm)
    xs=x[within&valid]
    covered=(within.sum()>=2 and valid[within].mean()>=.71 and len(xs)>0
             and xs[0]-a<=.65*ppm and b-xs[-1]<=.65*ppm
             and np.diff(xs).max(initial=0)<=max(.95*ppm,(b-a)*.105))
    if covered:
        ys=depth[within&valid]/ppm
    elif finding.get('kind')=='missing_paper':
        ys=near_shoulders(x,depth,valid,competing,local,strength,a,b,ppm)
    else:
        ys=None
    if ys is None or (finding.get('kind')=='retained_backing' and np.any(ys>-.14)):
        return None
    return [round(float(y),3) for y in np.quantile(ys,[.1,.9])]


def confirm_vinyl_faces(audit, faces, ppm):
    """Attach independently reproduced evidence for the existing border flags."""
    if not faces:
        return audit
    remaining,unmeasured,evidence=[],[],[]
    for key,destination in [('findings',remaining),('unmeasured',unmeasured)]:
        for finding in audit.get(key,()):
            side=finding['side']
            measured=confirms_interval(faces.get(side),finding,ppm)
            if measured is None or finding.get('kind') not in (None,'missing_paper','retained_backing'):
                destination.append(finding)
                continue
            evidence.append(dict(side=side,span_px=finding['span_px'],depth_mm=measured,
                                 original_finding=finding.get('kind',key),
                                 basis='continuous printed face measured in the original partial scans'))
    # Keep a trace of tiny areas of measured backing at a worn corner.
    # Their span and deepest point bound how much backing remains.
    corners = {}
    samples = audit.get('source_samples',{})
    lengths = audit.get('side_lengths',{})
    for index,finding in enumerate(remaining):
        if finding.get('kind')!='retained_backing':
            continue
        side=finding['side']
        turn=SIDES.index(side)
        length=lengths[side]
        a,b=finding['span_px']
        step=finding.get('sample_step_px',0)
        depth=finding.get('max_depth_mm',float('inf'))
        if min(b,length-1-a)+step/2>MAX_CORNER_REACH_MM*ppm:
            continue
        corner=(turn+int(b>length/2))%4
        area=(b-a+step)*depth/ppm
        adjacent=SIDES[(turn+1 if b>length/2 else turn-1)%4]
        supported=all(samples.get(edge,0)*step>=.67*lengths[edge] for edge in (side,adjacent))
        corners.setdefault(corner,[]).append((index,area,0<depth<=MAX_CORNER_BACKING_DEPTH_MM and supported))
    for group in corners.values():
        if all(supported for _,_,supported in group) and sum(area for _,area,_ in group)<=MAX_CORNER_BACKING_AREA_MM2:
            for index,area,_ in group:
                remaining[index]=dict(remaining[index],within_tolerance=True,corner_backing_area_mm2=round(area,3))
    status = ('conflict' if any(not f.get('within_tolerance') for f in remaining) else
              'unmeasured' if unmeasured else 'verified')
    return dict(audit,status=status,findings=remaining,unmeasured=unmeasured,
                confirmed_sections=[*audit.get('confirmed_sections',()),*evidence])
