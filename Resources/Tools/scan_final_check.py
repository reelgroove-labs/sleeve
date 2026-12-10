"""Recheck source observations after the final crop, orientation and detail merge."""
import json
from pathlib import Path
import numpy as np

PREFIX = 'cover line changes at a seam:'


def quarter_turn_matrix(shape, clockwise):
    height, width = shape[:2]
    if clockwise is None or abs(clockwise/90-round(clockwise/90)) > 1e-6:
        raise ValueError('No exact quarter turn geometry')
    quarter = round(clockwise/90) % 4
    return np.asarray(([[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                       [[0, -1, height-1], [1, 0, 0], [0, 0, 1]],
                       [[-1, 0, width-1], [0, -1, height-1], [0, 0, 1]],
                       [[0, 1, 0], [-1, 0, width-1], [0, 0, 1]])[quarter], float)


def recheck(image, folder, raw_to_final, why, detail=None):
    """Replace only supported seam warnings; absent evidence preserves doubt."""
    from scan_stitch import unresolved_seam_points
    from scan_window_detail import verified_final_points
    file = Path(folder)/'source-evidence.npz'
    if not file.is_file():
        return why, None
    notes, replacements, checked, restored, diagnostics = [], {}, 0, 0, []
    with np.load(file, allow_pickle=False) as data:
        mapping = raw_to_final @ np.vstack([data['analysis_to_raw'], [0, 0, 1]])
        mapping = mapping[:2]
        ppm = float(data['px_mm'])
        density = max(np.linalg.norm(mapping[:, 0]), np.linalg.norm(mapping[:, 1]))
        radius = max(7, round(2.4*ppm) | 1)//2 + max(3, round(.45*ppm) | 1) + max(1, round(.32*ppm))
        for pair in json.loads(str(data['pairs'])):
            key = pair['key'];points = data['points_'+key]
            sources = data['source_'+key];valid = data['valid_'+key]
            evidence = [patch if ok else None for patch, ok in zip(sources, valid)]
            if 'other_'+key in data.files:
                # The other scan of the pair also counts as evidence.
                evidence = [(patch, other if ok2 else None) for patch, other, ok2
                            in zip(evidence, data['other_'+key], data['othervalid_'+key])]
            centers = np.c_[points[:, :2], np.ones(len(points))] @ mapping.T
            changed = verified_final_points(image, detail, centers, np.full(len(points), radius*density)) if detail else np.zeros(len(points), bool)
            remaining = ~changed
            pending = []
            count = unresolved_seam_points(image, points[remaining], mapping, ppm, pending,
                                           evidence=[e for e, keep in zip(evidence, remaining) if keep])
            for x, y, reason in pending:
                diagnostics.append((mapping@[x, y, 1], reason, *pair['sources']))
            names = ' / '.join(pair['sources'])
            replacements[names] = count
            checked += len(points);restored += int(changed.sum())
            notes.append({'sources': pair['sources'], 'checked': len(points),
                          'confirmed_from_detail': int(changed.sum()), 'unconfirmed': count})
    updated, seen = [], set()
    for note in why:
        if note.startswith(PREFIX):
            names = note[len(PREFIX):].strip().rsplit(' (', 1)[0]
            if names in replacements:
                seen.add(names)
                if replacements[names]:
                    updated.append(f'{PREFIX} {names} ({replacements[names]} unconfirmed locations)')
                continue
        updated.append(note)
    for names, count in replacements.items():
        if names not in seen and count:
            updated.append(f'{PREFIX} {names} ({count} unconfirmed locations)')
    report = {'checked_observations': checked, 'confirmed_from_detail': restored, 'pairs': notes,
              'raw_to_final_px': np.asarray(raw_to_final).tolist()}
    if diagnostics:
        from scan_seam_probe import write_seam_diagnostics
        outlines = []
        try:
            recorded = json.loads((Path(folder) / 'locations.json').read_text()).get('source_outlines', [])
            for scan in recorded:
                projected = np.c_[scan['corners'], np.ones(4)] @ raw_to_final.T
                outlines.append({'scan': scan['scan'], 'corners': (projected[:, :2] / projected[:, 2:]).tolist()})
        except (OSError, ValueError, KeyError):
            pass
        report['details'] = str(write_seam_diagnostics(Path(folder)/'final', 'final', image,
                                                      diagnostics, ppm*density*25.4, outlines))
    return updated, report

def repair_gatefold_seam(image, folder, geometry, why, check, scan_metadata, scans, dpi):
    """Use one coherent source across a small blend discontinuity at a gatefold."""
    import cv2
    from scan_stitch import open_srgb

    if not check or not check.get('details') or len(check['pairs']) != 1:
        return why, check, None
    pair = check['pairs'][0]
    if not pair['unconfirmed'] or pair['unconfirmed'] > 12:
        return why, check, None
    locations = json.loads((Path(check['details'])/'locations.json').read_text())
    points = np.array([point['pixel'] for crop in locations['crops'] for point in crop['points']])
    if not points.size:
        return why, check, None
    px_mm = dpi / 25.4
    h, w = image.shape[:2]
    # Restrict the repair to a compact set of seam observations near the fold.
    vertical = w > h
    axes = points[:,0] if vertical else points[:,1]
    across = w if vertical else h
    if np.max(np.abs(axes-across/2)) > 8*px_mm or np.ptp(points,axis=0).max()>12*px_mm:
        return why, check, None
    margin = round(5.5*px_mm)
    x0,y0 = points.min(axis=0)-margin
    x1,y1 = points.max(axis=0)+margin+1
    if x0<0 or y0<0 or x1>w or y1>h:
        return why, check, None
    view = image[y0:y1,x0:x1,:3]
    baseline = view.copy()
    yy,xx = np.indices(view.shape[:2])
    distance = np.minimum.reduce([xx,x1-x0-1-xx,yy,y1-y0-1-yy])
    alpha = np.clip((distance-.35*px_mm)/(2.75*px_mm),0,1).astype(np.float32)
    border = (distance>=.5*px_mm)&(distance<=2.4*px_mm)
    if not border.any():
        return why, check, None
    metadata = {s['scan']:s['corners'] for s in json.loads(Path(scan_metadata).read_text())['scans']}
    available = {Path(p).name:p for p in scans}
    corners = np.float32([[x0,y0],[x1,y0],[x0,y1],[x1,y1]])
    reverse_geometry = np.linalg.inv(geometry)
    candidates = []
    for name in pair['sources']:
        if name not in metadata or name not in available:
            continue
        with open_srgb(available[name]) as original:
            width,height = original.size
            affine = cv2.getAffineTransform(np.float32(metadata[name][:3]),np.float32([[0,0],[width,0],[width,height]]))
            transform = affine@reverse_geometry
            uv = corners@transform[:,:2].T+transform[:,2]
            lo = np.floor(uv.min(axis=0)).astype(int)-4
            hi = np.ceil(uv.max(axis=0)).astype(int)+4
            if min(lo)<0 or hi[0]>=width or hi[1]>=height:
                continue
            src = cv2.cvtColor(np.asarray(original.crop((*lo,*hi))),cv2.COLOR_RGB2BGR)
        transform[:,2] += transform[:,:2]@[x0,y0]-lo
        aligned = cv2.warpAffine(src,transform,(x1-x0,y1-y0),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        delta = baseline[border].astype(np.float32)-aligned[border]
        gain = np.median(delta,axis=0)
        error = np.max(np.abs(delta-gain),axis=1)
        median,p90=np.quantile(error,[.5,.9])
        if max(abs(gain))>10 or median>22 or p90>48:
            continue
        mixed=np.clip(np.rint(baseline+(aligned+gain-baseline)*alpha[:,:,None]),0,255).astype(np.uint8)
        candidates.append((median,p90,name,mixed))
    for _,_,name,mixed in sorted(candidates,key=lambda row:row[:3]):
        view[:]=mixed
        accepted = False
        try:
            checked_why, report = recheck(image,folder,geometry,why)
            accepted = bool(report and report['checked_observations']
                            and not any(p['unconfirmed'] for p in report['pairs']))
            if accepted:
                return checked_why,report,name
        finally:
            if not accepted:
                view[:]=baseline
    return why,check,None
