"""Last-resort straight cut for a dark booklet face over a second sheet."""
from PIL import Image
from pathlib import Path

import cv2 as cv
import numpy as np

from scan_booklet_material import tile_key, aligned_band, checked_tile_frame
from scan_vinyl_overlap import edge_mappings
from scan_vinyl_jacket import adjusted_quad, fit_jacket, inset_quad, warp_jacket
from scan_edges import paper_edges
from scan_vinyl_margin import source_margin_corrections


def leaf_inset(strip, ppm):
    """Fit the least destructive straight line past a coherent lip or contact shadow."""
    depth, window, limit = round(2.4*ppm), round(2*ppm), round(.77*ppm)
    if strip.shape[0] < depth or strip.shape[1] < 40*window:
        return None
    a = strip[:depth, window:-window, :3].astype('float32')
    n = a.shape[1]//window
    a = a[:, :n*window].reshape(depth, n, window, 3)
    y = a.mean(3)
    profile = np.median(y, axis=2)
    core = profile[limit+3:]
    ref = np.median(core, axis=0)
    quiet = (np.ptp(core, axis=0)<23) & (ref<140) & (ref>21)
    if quiet.mean() < .95:
        return None
    delta = profile[:limit+3]-ref
    shadow = (delta < -np.maximum(12, .32*ref)) & (profile[:limit+3]<38)
    fibre = delta > np.maximum(19, .35*ref)
    dark = shadow[0].mean() > .07
    hits = (shadow if dark else fibre) & quiet
    span = np.any(hits[:5], axis=0)
    if not .07 <= span.mean() <= .87:
        return None
    end = np.max(np.where(hits & span, np.arange(len(hits))[:, None]+1, 0), axis=0)
    reserve = round(.12*ppm)
    pad = int(np.ceil(np.quantile(end[span], .93 if dark else .98))) + reserve
    if dark:
        pad = min(pad, limit)
    if pad > limit:
        return None
    signal = np.abs(y[:pad]-profile[:pad, :, None]) > 54
    chroma = np.ptp(a[:pad], axis=3) > 43
    if np.any((signal | chroma).mean(axis=(0, 2)) > .15):
        return None
    x = (np.arange(n)+1.5)/(n+2.)
    pairs = np.indices((pad+1, pad+1)).reshape(2, -1).T
    lines = pairs[:, 0, None]*(1-x) + pairs[:, 1, None]*x
    goal = np.minimum(pad, end+reserve)
    accept = (lines[:, span] >= goal[span]-.5).mean(axis=1) >= .98
    return pairs[accept][np.argmin(pairs[accept].sum(axis=1))]


def rectangle(image):
    h, w = image.shape[:2]
    return np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def leaf_candidate(stitch, scans, ppm):
    # The crop worker discards the temporary stitch sidecar. Recover its
    # geometry from the original (pre-repair) source-to-page transforms.
    path = Path(stitch['path'])
    inputs = {tile_key(p, scans): Path(p) for p in scans}
    if len(inputs)!=len(scans) or inputs.keys()!=stitch['placements'].keys():
        return None
    inverse_page = np.linalg.inv(np.asarray(stitch['frame'], dtype=float))
    tiles = {name: inverse_page @ frame for name,frame in stitch['placements'].items()}
    meta = dict(dpi=ppm*25.4, scans=[])
    for name, source in inputs.items():
        with Image.open(source) as tile:
            w,h = tile.size
        bounds = np.float32([[[0,0],[w,0],[w,h],[0,h]]])
        coords = cv.perspectiveTransform(bounds, tiles[name])[0]
        meta['scans'].append(dict(scan=name, corners=coords.tolist()))
    raw = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if raw is None:
        return None
    lines, _, _ = fit_jacket(raw, inputs, meta, ppm, paper_edges)
    corners = inset_quad(lines, .5*ppm)
    shifts = source_margin_corrections(corners, inputs, meta, ppm)
    if np.any(shifts):
        corners = adjusted_quad(corners, lines, shifts)
    # Keep Sleeve's reading direction. Both renders sample the stitch directly.
    face = warp_jacket(raw, corners)
    inverse = cv.getPerspectiveTransform(rectangle(face), corners)
    rel = np.array(stitch['frame']) @ inverse
    turns = round(np.arctan2(rel[1, 0], rel[0, 0])*2/np.pi) % 4
    face = np.rot90(face, -turns)
    corners = np.roll(corners, turns, axis=0)
    sides = [leaf_inset(np.rot90(face, i)[:round(2.4*ppm)], ppm) for i in range(4)]
    if [v is not None for v in sides] != [False, True, False, True]:
        return None
    normals = [(np.array(v), 0) for v in [(0,1), (-1,0), (0,-1), (1,0)]]
    rect = rectangle(face)
    quad = adjusted_quad(rect, normals, [(0,0), sides[1], (0,0), sides[3]])
    mapped = cv.perspectiveTransform(quad[None], cv.getPerspectiveTransform(rect, corners))[0]
    del face
    image = warp_jacket(raw, mapped)
    if image.shape[2] == 4 and image[:,:,3].min() < 250:
        return None
    frame = cv.getPerspectiveTransform(mapped, rectangle(image))
    frames = {k:(frame @ v).tolist() for k,v in tiles.items()}
    return image, frames, dict(right=sides[1].tolist(), left=sides[3].tolist())


def check_sources(image, scans, frames, ppm):
    """Require independent tile registration and continuous evidence along both sides."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask = np.ones(gray.shape, bool)
    h,w = gray.shape
    outside, inside = round(3*ppm), round(1.6*ppm)
    coverage = np.zeros((2,h), np.uint8)
    for path in scans:
        raw = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            return False
        frame = checked_tile_frame(cv.cvtColor(raw,cv.COLOR_BGR2GRAY), gray, mask, frames.get(tile_key(path, scans)))
        if frame is None:
            return False
        for index, turn in enumerate((1,3)):
            matrix = np.linalg.inv(frame) @ edge_mappings(h,w)[turn]
            sample = aligned_band(raw, matrix, outside, inside, h)
            if sample is None:
                continue
            band, valid = sample
            # A coloured backing must exist beyond the sheet and disappear before the cut.
            lab = cv.cvtColor(band, cv.COLOR_BGR2LAB).astype(np.float32)
            far = np.median(lab[:round(.45*ppm)], axis=0)
            inside_lab = np.median(lab[outside:outside+round(.3*ppm)], axis=0)
            backed = (np.linalg.norm(far[:,1:]-128, axis=1)>=12) & (far[:,0]>110)
            clear = (np.linalg.norm(inside_lab[:,1:]-far[:,1:], axis=1)>9) & (inside_lab[:,0]<145)
            coverage[index] += (valid.all(axis=0) & backed & clear)
    for counts in coverage:
        if np.mean(counts>1)<.05 or np.mean(counts>0)<.97:
            return False
        if any(not np.any(piece) for piece in np.array_split(counts, round(h/(2*ppm)))):
            return False
    return True


def quiet_border(image, ppm):
    # Reject lettering, coloured marks and residual paper lips on the new face.
    for turn in range(4):
        strip = np.rot90(image,turn)[:round(1.8*ppm),:,:3]
        light = strip.mean(axis=2)
        if np.any(np.ptp(strip.astype('int16'),axis=2)>65):
            return False
        for region in np.array_split(light, round(strip.shape[1]/(2*ppm)),axis=1)[1:-1]:
            if np.median(region)>130 or np.mean(region>155)>.025:
                return False
        if leaf_inset(np.rot90(image, turn)[:round(2.4*ppm)], ppm) is not None:
            return False
    return True


def protected_detail(before, after, old_frames, new_frames, ppm):
    key = next(iter(new_frames))
    transform = np.array(new_frames[key]) @ np.linalg.inv(np.array(old_frames[key]))
    old = rectangle(before)
    new = rectangle(after)
    if np.max(np.abs(cv.perspectiveTransform(old[None],transform)[0]-new)) > 1.6*ppm:
        return True
    # Look specifically at the old face pixels excluded by the new lines.
    for turn, mapping in enumerate(edge_mappings(*before.shape[:2])):
        strip = np.rot90(before,turn)[:round(2*ppm)]
        y,x = np.indices(strip.shape[:2],dtype=np.float32)
        coords = cv.perspectiveTransform(np.dstack((x,y)),transform @ mapping)
        axis = 1-turn%2
        removed = coords[:,:,axis] < 0 if turn in (0,3) else coords[:,:,axis] > new[2,axis]
        if strip.shape[2]==4:
            removed &= strip[:,:,3]>=128
        pixels = strip[:,:,:3].astype('float32')
        light = pixels.mean(axis=2)
        colour = (removed & (np.ptp(pixels,axis=2)>55)).astype('uint8')
        blobs = cv.connectedComponentsWithStats(colour)[2][1:]
        if any(area>.02*ppm**2 and (y0>1 or height>1) for _,y0,_,height,area in blobs):
            return True
        # A long pale fibre parallel to the edge is expected. Veto glyphs
        # reaching into the print and high-contrast shapes in the margin.
        ink = ((light>150) & removed).astype('uint8')
        for x0,y0,width,height,area in cv.connectedComponentsWithStats(ink)[2][1:]:
            # Frayed white paper is connected to the outside of a corner.
            corner = min(x0,strip.shape[1]-x0-width)==0 and y0==0
            lip = y0==0 and width>2.5*height and height<.4*ppm
            if area>=.04*ppm**2 and height>.20*ppm and not (corner or lip):
                return True
    return False


def retry_leaf(path, scans, ppm, review, frames, stitch):
    from scan_vinyl_booklet import audit_booklet_recovery
    from scan_paper_border_review import save
    if (review.get('status') not in ('conflict','unmeasured') or not frames or not stitch
            or not 5 <= ppm <= 78 or len(scans)<2 or review.get('reason')):
        return review
    if any(f['kind']!='missing_paper' for f in review.get('findings',())):
        return review
    current = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if current is None or min(current.shape[:2])<295*ppm:
        return review
    candidate = leaf_candidate(stitch, scans, ppm)
    if candidate is None:
        return review
    image, new_frames, shifts = candidate
    if (not quiet_border(image,ppm) or protected_detail(current,image,frames,new_frames,ppm)
            or not check_sources(image,scans,new_frames,ppm)):
        return review
    if image.shape[2]==3:
        image = cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    audit = audit_booklet_recovery(image,scans,new_frames,'bottom',ppm,None,registered_print=True)
    if audit is None:
        return review
    checked = audit[0]
    pending = checked['findings'] + checked['unmeasured']
    if (checked.get('reason') or any(item['side'] not in shifts for item in pending)
            or any(f['kind']!='missing_paper' or not 0 < f['depth_mm'] <= 1.6 for f in checked['findings'])):
        return review
    for item in pending:
        checked.setdefault('confirmed_sections',[]).append(dict(item,
            basis='the raw scan confirms the booklet cut at the upper leaf'))
    checked.update(status='verified',findings=[],unmeasured=[],booklet_source_frames=new_frames,
                   repaired=[dict(side=k,kind='upper booklet leaf',inset_px=v) for k,v in shifts.items()],
                   size_mm=[round(size/ppm,1) for size in image.shape[1::-1]])
    save(Path(path),image,opaque=True)
    return checked
