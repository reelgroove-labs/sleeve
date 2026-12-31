"""Independent material checks made on native strips of an assembled booklet."""
import cv2 as cv
import numpy as np
from pathlib import Path

from scan_paper_border import SIDES, backing_palette
from scan_paper_registration import register_paper
from scan_vinyl_face import confirms_interval, face_profiles, physical_face
from scan_vinyl_overlap import edge_mappings
from scan_booklet_edges import (blank_booklet_stock, booklet_edge_exposure, booklet_leaf_after_dark_gap,
                                merge_booklet_paper_faces, pale_booklet_face_after_shadow,
                                paper_corner_fibres,
                                quiet_white_exterior, scanner_paper_edge, unprinted_booklet_shadow,
                                visible_booklet_face_at_cut, white_backing_at_booklet_cut, white_scanner_paper_edge,
                                booklet_upper_leaf_edge, white_backing_dark_booklet_face)
from scan_booklet_raster import (merge_booklet_raster, printed_colour_boundary, printed_dot_boundary,
                                 quiet_booklet_corner_margin, raster_entries, raster_shadow_evidence)


BLANK_MARGIN = 'booklet margin confirmed as unprinted paper in the TIFF'
INSIDE_FACE = 'booklet cut confirmed just inside the original paper edge'
RETAINED_PRINT = 'source print reaches the booklet cut'
BLANK_SHOULDERS = 'blank booklet margin corroborated on both sides of a short gap'
CONFIRMED_RASTER = 'booklet printed raster measured at the finished cut'
CONFIRMED_MIXED = 'booklet ink and blank margin both confirmed in the TIFF'
CONFIRMED_RASTER_AT_CUT = 'original printed raster visible in the first retained pixels'
CONFIRMED_BOOKLET_MIXED = 'booklet paper face and printed margin confirmed in the TIFFs'
CONFIRMED_BOOKLET_TRIM = 'measured booklet trim lies within half a millimetre of the paper edge'
CONFIRMED_CLEAR_RASTER = 'unshadowed TIFF confirms the printed margin at the booklet cut'
CONFIRMED_NATIVE_RASTER_TRIM = 'native print trace confirms the booklet cut is inside the paper margin'
CONFIRMED_BLANK_COLLAR = 'matched TIFF shows an unprinted white margin between measured edge sections'
CONFIRMED_BOOKLET_FOLD = 'original scans confirm an unprinted booklet fold beside the cut'
CONFIRMED_BOOKLET_CORNER = 'minute measured booklet corner within the cut tolerance'
CONFIRMED_BOOKLET_OVERLAP = 'overlapping TIFF confirms the booklet edge without the cast shadow'
CONFIRMED_WHITE_BACKING = 'lit white backing bounds the booklet print at the cut'
CONFIRMED_BLANK_SHADOW = 'the TIFF shows only unprinted booklet stock under the shadow'
CONFIRMED_UPPER_LEAF = 'the raw scan confirms the booklet cut at the upper leaf'
CONFIRMED_DOT_BOUNDARY = 'the original print dots identify the booklet face past the scanner shadow'
CONFIRMED_WORN_CORNER = 'the light corner is textured paper fibre in the original TIFF'


def tile_key(path, scans):
    name = Path(path).name
    return str(Path(path)) if sum(Path(p).name == name for p in scans) > 1 else name


def tile_sources(scans, metadata):
    """Stitch order can differ from input order. Never guess between equal names."""
    sources = {}
    seen = set()
    for tile in metadata['scans']:
        name = tile['scan']
        matches = [i for i, p in enumerate(scans) if Path(p).name == name]
        if not matches:
            continue
        index = matches[0] if len(matches) == 1 else tile.get('source_index')
        if index not in matches:
            raise ValueError(f'Ambiguous booklet scan: {name}. Rebuild the stitch.')
        path = scans[index]
        key = tile_key(path, scans)
        if key in seen:
            raise ValueError(f'Repeated booklet scan: {key}')
        seen.add(key)
        sources[key] = (path, tile)
    return sources


def aligned_band(raw, transform, outside, inside, length, *, cut=None):
    points = np.stack(np.meshgrid(np.arange(length), np.arange(-outside, inside)), axis=-1).astype(np.float32)
    if cut is not None:
        points[:, :, 1] += cut
    sample = cv.perspectiveTransform(points, transform)
    x, y = sample[:, :, 0], sample[:, :, 1]
    h, w = raw.shape[:2]
    covered = (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
    if (covered.sum(axis=0) >= outside // 2).mean() < .05:
        return None
    return cv.remap(raw, x, y, cv.INTER_CUBIC), covered


def backed_outline(profile, covered, palette, zero, ppm):
    """Trace the scanner backing up to the paper using its measured hue."""
    colourful=palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.]
    if not len(colourful):
        return np.full(profile.shape[1],np.nan)
    hue=profile[:,:,1:]
    far=band_rows(-2.44,-1.80,zero,ppm)
    visible=covered[far]
    near=np.median(hue[far],axis=0)
    distance=np.linalg.norm(near[:,None]-colourful[None,:,1:],axis=2)
    anchors=(distance.min(axis=1)<=5.0)&(np.linalg.norm(near-128.,axis=1)>=12.)
    anchors &= visible.mean(axis=0)>=.8
    close=(np.linalg.norm(hue-near,axis=2)<=6.4)&covered
    close=cv.morphologyEx(close.astype(np.uint8),cv.MORPH_CLOSE,
                         np.ones((max(3,round(.16*ppm)|1),1),np.uint8))>0
    past=np.arange(len(profile))[:,None]
    line_start=zero-round(2.07*ppm)
    line_end=zero+round(.70*ppm)
    last=np.argmax(~close[line_start:line_end],axis=0)+line_start
    contiguous=close[line_start]&(~close[line_start:line_end]).any(axis=0)
    # A returned backing colour, away from the narrow transition, is
    # ambiguous with a second layer or a printed region of the same hue.
    outside=close & (past>=last-.40*ppm)&(past<=last-.09*ppm)
    inside=close & (past>=last+.32*ppm)&(past<=last+.64*ppm)
    confirmed=anchors & contiguous & (outside.sum(axis=0)>=max(2,round(.22*ppm)))
    confirmed &= inside.sum(axis=0)<=max(1,round(.085*ppm))
    confirmed &= (last>=zero-1.68*ppm)&(last<=zero+.48*ppm)
    return np.where(confirmed,last-zero,np.nan)


def band_rows(lo,hi,zero,ppm):
    return slice(zero+round(lo*ppm),zero+round(hi*ppm))


def corroborate_blank_gaps(columns, depths, quiet, zero, ppm):
    """Bridge a short interruption only when that TIFF also shows quiet paper."""
    known = np.flatnonzero(np.isfinite(depths))
    result = depths.copy()
    for left, right in zip(known[:-1], known[1:]):
        if right == left + 1 or columns[right] - columns[left] > 2.65 * ppm:
            continue
        if abs(depths[left] - depths[right]) > .23 * ppm:
            continue
        gap = slice(left+1, right)
        edge = np.interp(columns[gap], columns[[left, right]], depths[[left, right]])
        rows = np.arange(len(quiet))[:,None] - zero
        interval = (rows >= np.minimum(edge + .15 * ppm, -.12 * ppm)) & (rows < .22 * ppm)
        if np.where(interval, quiet[:,gap], True).all():
            result[gap] = edge
    return result


def material_band(band, covered, palette, outside, ppm):
    """Measure paper or continuous print at the crop line in a registered TIFF."""
    length=band.shape[1]
    columns=np.arange(3,length-3,max(1,round(.16*ppm)))
    lab=cv.cvtColor(band,cv.COLOR_BGR2LAB).astype(np.float32)
    smooth=cv.GaussianBlur(lab,(0,0),max(1.0,.13*ppm),sigmaY=max(.65,.023*ppm))
    profile=smooth[:,columns]
    valid=covered[:,columns]
    face=backed_outline(profile,valid,palette,outside,ppm)
    core=np.arange(len(profile))[:,None]-outside
    rough=np.linalg.norm(lab-cv.GaussianBlur(lab,(max(3,round(.36*ppm)|1),1),max(.70,.063*ppm)),axis=2)
    rough_core=cv.blur(rough,(max(3,round(.19*ppm))|1,1))[:,columns]
    ref=np.median(profile[band_rows(.11,.56,outside,ppm)],axis=0)
    neutral=(ref[:,0]>=183) & (np.linalg.norm(ref[:,1:]-128.,axis=1)<=12.)
    differences=profile-ref
    chroma=np.linalg.norm(differences[:,:,1:],axis=2)
    # Shadow may shift paper brightness smoothly. A change in hue or in
    # the native texture of the omitted strip is stronger evidence of ink.
    start = np.where(np.isfinite(face), np.maximum(face+max(2,round(.12*ppm)),-.34*ppm), -.34*ppm)
    close = (core >= start) & (core<.23*ppm)
    lid = np.median(profile[band_rows(-2.44,-1.80,outside,ppm),:,1:],axis=0)-ref[:,1:]
    projected = (differences[:,:,1:] * lid).sum(axis=2) / np.maximum(np.square(lid).sum(axis=1),1)
    shade = np.linalg.norm(differences[:,:,1:]-projected[:,:,None]*lid,axis=2)
    same_hue_shadow = (shade<=5.4) & (projected>=-.26) & (projected<=.82)
    blank_area=((chroma<=10.5)|(same_hue_shadow)) & ((differences[:,:,0]>=-62.)|same_hue_shadow)
    consistent=np.where(close,blank_area & valid,True).all(axis=0)
    smooth_stock=np.where(close,rough_core,0).max(axis=0)<=6.0
    outer = (core>=face+.20*ppm)&(core<-.34*ppm)
    different_colour = (shade>=7.)&(chroma>=9.3)&(rough_core>=4.)
    dark_strokes = (rough_core>=10.)&((ref[:,0]-profile[:,:,0])>=23.)&~same_hue_shadow
    pigment = ((different_colour|dark_strokes)&outer).sum(axis=0)>=max(2,round(.082*ppm))
    blank=(neutral & consistent & smooth_stock & ~pigment & np.isfinite(face) & (face<=0))
    # A smooth cast shadow can hide the scanner hue right at the face.
    # Require the entire transition into the pale stock to be free of
    # native print texture and of a second, incompatible colour.
    plateau = (abs(differences[:,:,0])<=9.) & (chroma<=5.7) & valid
    closed=cv.morphologyEx(plateau.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,1),np.uint8))>0
    before=closed[:outside+1]
    near_entry=np.argmax(~before[::-1],axis=0)
    pale_start=1-near_entry
    shadow_rows=(core>=-1.65*ppm)&(core<pale_start-.10*ppm)
    print_like = (rough_core>=6.8) | (((shade>6.) & (chroma>=8.)) & (rough_core>=3.3))
    shadow_free=np.where(shadow_rows,~print_like & valid,True).all(axis=0)
    palette_chroma=palette[np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.,1:]
    anchor = np.zeros(len(columns),bool)
    if len(palette_chroma):
        outside_colour=ref[:,1:]+lid
        anchor=np.linalg.norm(outside_colour[:,None]-palette_chroma[None],axis=2).min(axis=1)<=5.
    before_stock = (core >= pale_start - .57 * ppm) & (core <= pale_start - .16 * ppm)
    dark_test = np.maximum(1, before_stock.sum(axis=0))
    dark_level = np.where(before_stock, profile[:,:,0], 0).sum(axis=0) / dark_test
    outside_level = np.median(profile[band_rows(-2.44,-1.80,outside,ppm),:,0], axis=0)
    texture = np.where(before_stock, rough_core, 0).sum(axis=0) / dark_test
    slope = -np.diff(profile[:,:,0], axis=0)
    outgoing = (core[:-1] >= pale_start - 1.12 * ppm) & (core[:-1] <= pale_start - .38 * ppm)
    falls = np.where(outgoing, np.maximum(slope,0.), 0.)
    diffuse = (falls.sum(axis=0) >= 17.) & (falls.max(axis=0) <= .52 * falls.sum(axis=0))
    trough = (np.where(before_stock, valid, True).all(axis=0)
              & diffuse & (outside_level-dark_level>=33.) & (ref[:,0]-dark_level>=45.) & (texture<=4.2))
    at_stock = (core >= pale_start + .04 * ppm) & (core < .25 * ppm)
    quiet_stock = np.where(at_stock, blank_area & valid & (rough_core <= 5.8), True).all(axis=0)
    only_shadow = (anchor & neutral & consistent & smooth_stock & (shadow_free | (trough & quiet_stock))
                   & (pale_start>=-1.40*ppm)&(pale_start<=-.045*ppm)
                   & (~before.all(axis=0))&(np.linalg.norm(lid,axis=1)>=12.))
    # A thick shadow over plain white stock can fill the usual strip
    # outside the edge. Look at the actual transition and the blank paper
    # immediately after it, including native texture and any dark marks.
    white = (ref[:,0]>=229.) & (np.linalg.norm(ref[:,1:]-128.,axis=1)<=5.)
    neutral_stock=(abs(differences[:,:,0])<=19.) & (chroma<=5.2) & (rough_core<=5.)
    stock_rows = (core >= pale_start-.06*ppm) & (core < .25*ppm)
    clean_stock = np.where(stock_rows,neutral_stock & valid,True).all(axis=0)
    flank_rows = (core >= pale_start-.48*ppm) & (core < pale_start-.075*ppm)
    flank = np.where(flank_rows,profile[:,:,0],255.).min(axis=0)
    exterior = (core>=-2.28*ppm) & (core < pale_start-.06*ppm)
    no_ink = np.where(exterior,(rough_core<=5.4) & valid,True).all(axis=0)
    shadow_colour = np.where(flank_rows,same_hue_shadow | (chroma <= 6.4),True).all(axis=0)
    pure_stock = (white & clean_stock & no_ink & shadow_colour & (anchor | diffuse)
                  & ~pigment & ((ref[:,0]-flank)>=15.)
                  & (-1.92*ppm<=pale_start) & (pale_start<=-.085*ppm) & (~before.all(axis=0)))
    blank_face=np.where(blank,face,np.where(only_shadow|pure_stock,pale_start,np.nan))
    # Check the interrupted section itself. Dark marks or a different
    # hue invalidate a straight blank margin even between good shoulders.
    quiet = (anchor & neutral & ~pigment) & valid & blank_area & (rough_core <= 6.4)
    blank_face = corroborate_blank_gaps(columns, blank_face, quiet, outside, ppm)
    left=outside-max(2,round(.47*ppm))
    right=outside-max(1,round(.10*ppm))
    leading=rough_core[left:right].mean(axis=0)
    inside=rough_core[outside+2:outside+round(.53*ppm)].mean(axis=0)
    across=np.linalg.norm(profile[outside-round(.19*ppm)]-profile[outside+round(.15*ppm)],axis=1)
    ink=(valid[left:outside+round(.53*ppm)].all(axis=0)&(leading>=4.5)
         &(inside>=4.0)&(leading>=.45*inside)&(across<=27.))
    ink |= pigment | (~smooth_stock & np.isfinite(face))
    prefix = band_rows(.0, .13, outside, ppm)
    body = band_rows(.22, .58, outside, ppm)
    at_cut = np.mean(rough_core[prefix], axis=0)
    printed = (valid[prefix].all(axis=0) & valid[body].all(axis=0)
               & (at_cut >= np.maximum(5., .60 * rough_core[body].mean(axis=0))))
    return columns,blank_face,ink,face,printed


def merge_readings(readings):
    columns = readings[0][0]
    pale = np.fmax.reduce([row[1] for row in readings])
    ink = np.logical_or.reduce([row[2] for row in readings])
    contour = np.fmax.reduce([row[3] for row in readings])
    printed = np.logical_or.reduce([row[4] for row in readings])
    return columns, pale, ink, contour, printed


def checked_tile_frame(raw, output, mask, placement):
    """Use a stitch placement only when the rendered print confirms it."""
    if placement is None:
        return None
    frame = np.asarray(placement,np.float64)
    if frame.shape != (3,3) or not np.isfinite(frame).all() or abs(np.linalg.det(frame)) < .1:
        return None
    h,w = raw.shape
    yh,xw = output.shape
    u,v = np.meshgrid(np.linspace(.11,.89,7),np.linspace(.11,.89,7))
    points = np.column_stack((u.ravel()*w,v.ravel()*h)).astype(np.float32)
    places = cv.perspectiveTransform(points[None],frame)[0]
    inverse = np.linalg.inv(frame)
    supported = []
    fine_support = []
    for (x,y) in np.rint(places).astype(int):
        if not (42 <= x < xw-42 and 42 <= y < yh-42) or not mask[y-34:y+35,x-34:x+35].all():
            continue
        extract = inverse @ np.float64([[1,0,x-30],[0,1,y-30],[0,0,1]])
        tile = cv.warpPerspective(raw,extract,(61,61),flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC)
        target = output[y-34:y+35,x-34:x+35]
        if tile.std() >= 3.8:
            scores = cv.matchTemplate(target,tile,cv.TM_CCOEFF_NORMED)
            _,score,_,(a,b) = cv.minMaxLoc(scores)
            if score >= .84 and abs(a-4)<=2 and abs(b-4)<=2:
                supported.append((x,y,a-4,b-4))
        else:
            # Blank paper can still carry reproducible fibres and scanner
            # detail. A flat patch or a repeating pattern is not a match.
            tile = tile.astype(np.float32)
            tile -= cv.GaussianBlur(tile,(0,0),1.25)
            if tile.std() < .24:
                continue
            detail = target.astype(np.float32)
            detail -= cv.GaussianBlur(detail,(0,0),1.25)
            scores = cv.matchTemplate(detail,tile,cv.TM_CCOEFF_NORMED)
            _, score, _, (a,b) = cv.minMaxLoc(scores)
            competitors = scores.copy()
            competitors[max(0,b-1):b+2,max(0,a-1):a+2] = -1
            if score >= .64 and score-competitors.max() >= .24 and abs(a-4)<=2 and abs(b-4)<=2:
                fine_support.append((x,y,a-4,b-4))
    minimum = 10
    if len(supported) < minimum:
        supported.extend(fine_support)
        minimum = 18
    if len(supported) < minimum:
        return None
    support = np.float32(supported)
    hull = cv.convexHull(support[:,:2].copy())
    dx,dy = np.median(support[:,2:],axis=0)
    if cv.contourArea(hull) < .095*w*h or np.quantile(abs(support[:,2:]-(dx,dy)),.9) > 1:
        return None
    return np.float64([[1,0,dx],[0,1,dy],[0,0,1]]) @ frame


def measure_booklet(image, sources, ppm, *, sides=SIDES, raster=None, source_frames=None, native=None, paper=None,
                    edge_evidence=None, atlas=None, grounded_raster=None, colour_edges=None, colour_ink=None):
    from scan_booklet_native import corroborated_stitched_face, native_donor

    height, width = image.shape[:2]
    lengths = (width, height, width, height)
    outside, inside = round(2.55 * ppm), round(1.05 * ppm)
    gray = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    opaque = image.shape[2] == 3
    mask = np.ones(gray.shape, np.bool_) if opaque else image[:, :, 3] >= 128
    cuts = [None] * 4 if opaque else [np.rot90(mask, turn).argmax(axis=0) for turn in range(4)]
    contrast = cv.createCLAHE(clipLimit=6., tileGridSize=(16,16))
    enhanced = None
    measured = {side: [] for side in sides}
    rasters = {side: [] for side in sides}
    exact_rasters = {side: [] for side in sides}
    contours = {side: [] for side in sides}
    exposures = {side: [] for side in sides}
    overlap_faces = {}
    edge_profiles = {}
    atlas_sources = {side: [] for side in sides}
    white_exteriors = {side: [] for side in sides}
    folded_stock = {side: [] for side in sides}
    visible_faces = {side: [] for side in sides}
    light_backing = {side: [] for side in sides}
    shaded_stock = {side: [] for side in sides}
    press_dots = {side: [] for side in sides}
    corner_fibres = {side: [] for side in sides}
    leaf_sources = {side: [] for side in sides}
    layered_sources = {side: [] for side in sides}
    leaf_faces = {}
    coloured_backings = {side: [] for side in sides} if colour_edges is not None else None
    coloured_print = {side: [] for side in sides} if colour_ink is not None else None
    cv.setRNGSeed(1)
    for path in sources:
        raw = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if raw is None:
            continue
        raw_gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
        # The stitch placement uses the same sampling transform as the
        # output. Confirm that placement in the PNG before using it. A
        # feature fit is a fallback when a tile lacks enough matched patches.
        placement = source_frames.get(tile_key(path, sources)) if source_frames else None
        matched = checked_tile_frame(raw_gray, gray, mask, placement)
        frame = matched
        if frame is None:
            frame = register_paper(raw_gray, gray, mask, vinyl_tile=True)
        if frame is None:
            if enhanced is None:
                enhanced = contrast.apply(gray)
            frame = register_paper(contrast.apply(raw_gray), enhanced, mask, vinyl_tile=True)
        if frame is None:
            continue
        reverse = np.linalg.inv(frame)
        palette = backing_palette(raw)
        for turn, (side, matrix, length, cut) in enumerate(zip(SIDES, edge_mappings(height, width), lengths, cuts)):
            if side not in measured:
                continue
            samples = aligned_band(raw, reverse @ matrix, outside, inside, length, cut=cut)
            if samples is not None:
                reading = material_band(*samples, palette, outside, ppm)
                edge = None
                if matched is not None and (native is not None or paper is not None):
                    fold = np.full(len(reading[0]),np.nan) if edge_evidence is not None else None
                    edge = scanner_paper_edge(*samples,palette,reading[0],outside,ppm,folded=fold)
                    if coloured_backings is not None and np.isfinite(edge).any():
                        # The scan background can be visible beyond a deep cast shadow.
                        wide_depth = round(4.*ppm)
                        wide = aligned_band(raw,reverse @ matrix,wide_depth,inside,length,cut=cut)
                        if wide is not None:
                            direct = scanner_paper_edge(*wide,palette,reading[0],wide_depth,ppm)
                            coloured_backings[side].append(direct)
                    white_edge = white_scanner_paper_edge(*samples,palette,reading[0],outside,ppm)
                    if np.any(~np.isfinite(white_edge) & ~np.isfinite(edge)):
                        dark_face = white_backing_dark_booklet_face(*samples,reading[0],outside,ppm)
                        white_edge = np.where(np.isfinite(white_edge),white_edge,dark_face)
                    white_face = ~np.isfinite(edge) & np.isfinite(white_edge)
                    edge = np.where(np.isfinite(edge),edge,white_edge)
                    stock = blank_booklet_stock(*samples,reading[0],edge,outside,ppm)
                    blank_shadow = None
                    if fold is not None:
                        blank_shadow = unprinted_booklet_shadow(*samples,reading[0],edge,outside,ppm)
                        if np.any(np.isfinite(edge) & (edge<-.62*ppm) & ~np.isfinite(blank_shadow)):
                            pale_face = pale_booklet_face_after_shadow(*samples,reading[0],outside,ppm)
                            pale_margin = unprinted_booklet_shadow(*samples,reading[0],pale_face,outside,ppm)
                            blank_shadow = np.fmax(blank_shadow,pale_margin)
                    native_columns = samples[1][outside,reading[0]]
                    known = (np.isfinite(edge) | np.isfinite(stock) | np.isfinite(reading[1])) & native_columns
                    extend_shadow_check = False
                    if blank_shadow is not None:
                        inside_stock = np.median(samples[0][outside+round(.28*ppm):outside+round(.66*ppm),
                                                            reading[0]],axis=0)
                        pale_stock = ((inside_stock.min(axis=1)>=222.) & (np.ptp(inside_stock,axis=1)<=10.))
                        unresolved_shadow = ~np.isfinite(blank_shadow)
                        extend_shadow_check = (np.any(unresolved_shadow & (edge<-1.65*ppm))
                                               or np.count_nonzero(native_columns & pale_stock & (edge<-.62*ppm)
                                                                   & unresolved_shadow)>=3)
                    if known.sum()<.84*native_columns.sum() or extend_shadow_check:
                        # The wider strip can see past a fold's cast shadow.
                        # Keep readings from the narrow strip where it already
                        # has evidence and never extend the depth search.
                        wide_depth = round(4.10*ppm)
                        window = aligned_band(raw,reverse @ matrix,wide_depth,inside,length,cut=cut)
                        if window is not None:
                            wide_face = scanner_paper_edge(*window,palette,reading[0],wide_depth,ppm)
                            wide_white = white_scanner_paper_edge(*window,palette,reading[0],wide_depth,ppm)
                            white_face |= ~np.isfinite(edge) & ~np.isfinite(wide_face) & np.isfinite(wide_white)
                            wide_face = np.where(np.isfinite(wide_face),wide_face,wide_white)
                            wide_stock = blank_booklet_stock(*window,reading[0],wide_face,wide_depth,ppm)
                            if blank_shadow is not None:
                                wide_shadow = unprinted_booklet_shadow(*window,reading[0],wide_face,wide_depth,ppm)
                                unexplained = (~np.isfinite(blank_shadow) & ~np.isfinite(wide_shadow)
                                               & (np.fmax(edge,wide_face)<-.62*ppm))
                                if unexplained.any():
                                    # A wide band can still see the coloured backing
                                    # beyond a cast shadow that fills the narrow band.
                                    shadow_columns = reading[0][unexplained]
                                    pale_face = pale_booklet_face_after_shadow(*window,shadow_columns,wide_depth,ppm)
                                    wide_shadow[unexplained] = unprinted_booklet_shadow(
                                        *window,shadow_columns,pale_face,wide_depth,ppm)
                                blank_shadow = np.fmax(blank_shadow,wide_shadow)
                            edge = np.where(np.isfinite(edge),edge,wide_face)
                            stock = np.where(np.isfinite(stock),stock,wide_stock)
                    blank = np.fmax(reading[1],np.where(reading[2],np.nan,stock))
                    reading = reading[0],blank,*reading[2:]
                    if fold is not None:
                        folded_stock[side].append(fold)
                        white_exteriors[side].append(quiet_white_exterior(*samples,palette,reading[0],outside,ppm))
                        edge_columns = reading[0]
                        view = np.rot90(image,turn)
                        cut_rows = cut[edge_columns] if cut is not None else np.zeros(len(edge_columns),np.int32)
                        rows = np.minimum(len(view)-1,cut_rows+np.arange(max(2,round(.16*ppm)))[:,None])
                        raw_rows = samples[0][outside:outside+len(rows),edge_columns]
                        exported = view[rows,edge_columns,:3].astype(np.float32)
                        difference = exported-raw_rows
                        same_pixels = abs(difference).mean(axis=(0,2))<=11.
                        dot_edge = printed_dot_boundary(*samples,edge_columns,outside,ppm)
                        press_dots[side].append(np.where(same_pixels,dot_edge,np.nan))
                        tip_width = min(length//2,round(1.7*ppm))
                        tips = np.r_[np.arange(tip_width),np.arange(length-tip_width,length)]
                        tip_rows = cut[tips] if cut is not None else np.zeros(len(tips),np.int32)
                        tip_rows = np.minimum(len(view)-1,tip_rows+np.arange(len(rows))[:,None])
                        native_tips = samples[0][outside:outside+len(rows),tips].astype(np.float32)
                        same_tip = abs(view[tip_rows,tips,:3]-native_tips).mean(axis=(0,2))<=11.
                        fibres = paper_corner_fibres(*samples,tips,outside,ppm)
                        corner_fibres[side].append((tips,same_tip & fibres))
                        material_at_cut = visible_booklet_face_at_cut(*samples,edge_columns,edge,outside,ppm)
                        visible_faces[side].append(same_pixels & material_at_cut)
                        bright_backing = white_backing_at_booklet_cut(*samples,edge_columns,outside,ppm)
                        delta = np.median(difference,axis=0)
                        same_stock = ((abs(delta).max(axis=1)<=22.) & (np.ptp(delta,axis=1)<=8.)
                                      & (abs(difference-delta).mean(axis=(0,2))<=5.))
                        if coloured_print is not None and np.any(np.linalg.norm(palette[:,1:]-128.,axis=1)>=12.):
                            colour_edge = printed_colour_boundary(*samples,edge_columns,outside,ppm,palette)
                            colour_dots = printed_dot_boundary(*samples,edge_columns,outside,ppm,palette=palette)
                            matches = same_stock & samples[1][outside,edge_columns]
                            quiet_corner = quiet_booklet_corner_margin(*samples,edge_columns,outside,ppm)
                            coloured_print[side].append((np.where(matches,colour_edge,np.nan),
                                                        np.where(matches,colour_dots,np.nan),
                                                        matches & quiet_corner))
                        light_backing[side].append(same_pixels & bright_backing)
                        shaded_stock[side].append(np.where(same_pixels | same_stock,blank_shadow,np.nan))
                        # A pale fibre ridge belongs to the upper page. The
                        # backing may continue under it to a lower leaf even
                        # when the sharpest transition in this TIFF is the ridge.
                        exterior_edge = np.fmin(edge,reading[3])
                        if np.count_nonzero(exterior_edge<-.67*ppm)>=max(5,round(10.*ppm/np.median(np.diff(edge_columns)))):
                            leaf = booklet_upper_leaf_edge(*samples,edge_columns,exterior_edge,outside,ppm)
                            layered = booklet_leaf_after_dark_gap(*samples,edge_columns,exterior_edge,outside,ppm)
                            # The farther trace can be another page in the stack.
                            # Match the adjacent pixels in this particular TIFF,
                            # allowing the stitch's measured exposure adjustment.
                            observed_leaf = np.where(same_pixels | same_stock,layered,np.nan)
                            leaf_sources[side].append((samples[0],None,None,None,edge_columns,None,samples[1],leaf))
                            layered_sources[side].append(observed_leaf)
                    if paper is not None:
                        contours[side].append(edge)
                        exposures[side].append(booklet_edge_exposure(*samples,reading[0],edge,outside,ppm,white_face=white_face))
                        if atlas is not None:
                            atlas_sources[side].append((samples[0],None,None,None,reading[0],None,samples[1],edge))
                measured[side].append(reading)
                texture = (raster_entries(*samples,outside,ppm,verify_exterior=True)
                           if raster is not None or grounded_raster is not None
                           or (native is not None and matched is not None) else None)
                if raster is not None or grounded_raster is not None:
                    if matched is None:
                        clear = shadow = np.zeros(len(texture[0]),bool)
                    else:
                        clear,shadow = raster_shadow_evidence(samples[0],texture,outside,ppm)
                    rasters[side].append((*texture,clear,shadow))
                    if grounded_raster is not None and matched is not None:
                        exact_rasters[side].append((*texture,clear,shadow))
                if edge_evidence is not None and matched is not None:
                    band, visible = samples
                    profile, offsets = face_profiles(band,visible.all(axis=0),outside,ppm,reading[0])
                    old_profile = edge_profiles.get(side)
                    edge_profiles[side] = (profile if old_profile is None else np.maximum(old_profile[0],profile),
                                           offsets,reading[0],length)
                if native is not None and matched is not None:
                    old_cut = cut if cut is not None else np.zeros(length,np.int32)
                    donor = native_donor(samples,np.rot90(image,turn),old_cut,outside,ppm,reading,texture,edge)
                    if donor is not None:
                        native.setdefault(side,[]).append(donor)
    if raster is not None:
        for side, readings in rasters.items():
            if readings:
                raster[side] = merge_booklet_raster(readings,ppm)
    if grounded_raster is not None:
        for side, readings in exact_rasters.items():
            if readings:
                grounded_raster[side] = merge_booklet_raster(readings,ppm)
    if colour_edges is not None:
        for side, readings in coloured_backings.items():
            if readings:
                # Where the acquisitions disagree, do not extend beyond the nearer edge.
                colour_edges[side] = measured[side][0][0],np.fmax.reduce(readings)
    if colour_ink is not None:
        for side, readings in coloured_print.items():
            if readings:
                # Preserve the measured raster separately from colour. A
                # coloured lower leaf is not earlier print on the top page.
                colours, dots, quiet = zip(*readings)
                colour_ink[side] = (measured[side][0][0],np.fmin.reduce(colours),np.fmin.reduce(dots),
                                    np.logical_or.reduce(quiet))
    if paper is not None:
        for side, readings in contours.items():
            if readings:
                merged, overlap = merge_booklet_paper_faces(readings,exposures[side],ppm)
                paper[side] = measured[side][0][0],merged
                overlap_faces[side] = overlap
        if atlas is not None:
            assembled, frame = atlas
            to_atlas = np.linalg.inv(frame)
            mappings = edge_mappings(height,width)
            for side, donors in atlas_sources.items():
                if not donors or side not in paper:
                    continue
                turn = SIDES.index(side)
                sample = aligned_band(assembled,to_atlas@mappings[turn],outside,inside,lengths[turn],cut=cuts[turn])
                if sample is None:
                    continue
                band, available = sample
                if band.shape[2]==4:
                    available &= band[:,:,3]>=250
                face = corroborated_stitched_face(band[:,:,:3],available,donors,outside,ppm,full_band=True)
                if face is not None:
                    columns, consensus = paper[side]
                    original = overlap_faces[side]
                    stitched = np.where(np.isfinite(face),face,consensus)
                    paper[side] = columns,np.where(np.isfinite(original),original,stitched)
        for side, donors in leaf_sources.items():
            if not donors:
                continue
            traces = [item[7] for item in donors]
            inner = np.fmax.reduce(traces)
            outer = np.fmin.reduce(traces)
            leaf = np.where(inner-outer<=.42*ppm,inner,np.nan)
            if atlas is not None:
                turn = SIDES.index(side)
                sample = aligned_band(assembled,to_atlas@mappings[turn],outside,inside,lengths[turn],cut=cuts[turn])
                if sample is not None:
                    band, visible = sample
                    if band.shape[2]==4:
                        visible &= band[:,:,3]>=250
                    used = corroborated_stitched_face(band[:,:,:3],visible,donors,outside,ppm,full_band=True)
                    if used is not None:
                        leaf = np.where(np.isfinite(used),used,leaf)
            if layered_sources[side]:
                lower = np.fmin.reduce(layered_sources[side])
                upper = np.fmax.reduce(layered_sources[side])
                compatible = np.where(upper-lower<=.20*ppm,upper,np.nan)
                leaf = np.where(np.isfinite(leaf),leaf,compatible)
            leaf_faces[side] = leaf
    if edge_evidence is not None:
        for side, (profile, offsets, columns, length) in edge_profiles.items():
            readings = rasters[side]
            clear = [np.where(value[2],value[1],np.nan) for value in readings]
            if clear:
                earliest = np.fmin.reduce(clear)
                latest = np.fmax.reduce(clear)
                clear = np.where(latest-earliest<=.18*ppm,earliest,np.nan)
            else:
                clear = np.full(len(columns),np.nan)
            white = np.logical_or.reduce(white_exteriors[side]) if white_exteriors[side] else np.zeros(len(columns),bool)
            fold = np.fmax.reduce(folded_stock[side]) if folded_stock[side] else np.full(len(columns),np.nan)
            at_cut = np.logical_or.reduce(visible_faces[side]) if visible_faces[side] else np.zeros(len(columns),bool)
            native_trace = grounded_raster.get(side) if grounded_raster is not None else None
            overlap = overlap_faces.get(side)
            lit_trim = np.logical_or.reduce(light_backing[side]) if light_backing[side] else None
            blank_shadow = np.fmax.reduce(shaded_stock[side]) if shaded_stock[side] else None
            dots = np.fmin.reduce(press_dots[side]) if press_dots[side] else None
            fibres = None
            if corner_fibres[side]:
                tip_readings = corner_fibres[side]
                fibres = tip_readings[0][0],np.logical_or.reduce([line for _,line in tip_readings])
            edge_evidence[side] = (columns,clear,physical_face(profile,offsets,columns,length,ppm),
                                   white,fold,native_trace,at_cut,overlap,lit_trim,blank_shadow,fibres,dots,leaf_faces.get(side))
    return {side: merge_readings(readings) for side, readings in measured.items() if readings}


def verified_interval(columns, selected, good, start, stop, ppm):
    positions = columns[selected & good]
    return (selected.sum() >= 3 and len(positions) >= .94 * selected.sum()
            and positions[0] - start <= .45 * ppm and stop - positions[-1] <= .45 * ppm
            and np.diff(positions).max(initial=0.) <= .85 * ppm)


def confirmed_upper_leaf_interval(columns, leaf, start, stop, ppm):
    """Verify a raised edge through a single missing sample at an interval endpoint."""
    limit = .50*ppm+1.
    inside = (columns>=start) & (columns<=stop)
    near = (leaf>=-limit) & (leaf<=max(1.,.04*ppm))
    if verified_interval(columns,inside,near,start,stop,ppm):
        return inside & near
    chosen = np.flatnonzero(inside)
    if len(chosen)<8 or not .9*ppm<=stop-start<=3.*ppm:
        return None
    gap = chosen[~near[chosen]]
    if len(gap)!=1 or not np.isnan(leaf[gap[0]]) or gap[0] not in (chosen[0],chosen[-1]):
        return None
    good = chosen[near[chosen]]
    if np.ptp(leaf[good])>.085*ppm or np.diff(columns[chosen]).max()>.19*ppm:
        return None
    if max(columns[good[0]]-start,stop-columns[good[-1]])>.20*ppm:
        return None
    return inside & near


def confirmed_booklet_fringe(section, audit, columns, optical, native, dots, quiet, ppm):
    """Measure a narrow optical fringe with a second view of the printed surface."""
    start, stop = section['span_px']
    if stop-start>9.*ppm:
        return None
    chosen = (columns>=start) & (columns<=stop)
    if np.count_nonzero(chosen)<8:
        return None
    face = (optical>=-.25*ppm) & (optical<=.18*ppm)
    print_line = np.where(np.isfinite(native),native,dots)
    print_agrees = (abs(print_line-optical)<=.18*ppm) & (print_line>=-.25*ppm)
    length = audit['side_lengths'][section['side']]
    corner = min(stop,length-1-start)<=3.5*ppm and min(start,length-1-stop)<=.25*ppm
    if corner:
        tip = (SIDES.index(section['side']) + (1 if stop>length/2 else -1)) % 4
        if any(other['side']==SIDES[tip] for key in ('findings','unmeasured') for other in audit[key]):
            return None
        # Worn fibres at the tip can interrupt one of the two scans. A
        # close dot trace and measured quiet backing still bound the edge.
        bounded_tip = quiet & np.isnan(optical) & (dots>=-.16*ppm) & (dots<=.18*ppm)
    else:
        bounded_tip = np.zeros(len(columns),bool)
    agrees = (face & print_agrees) | bounded_tip
    if not verified_interval(columns,chosen,agrees,start,stop,ppm):
        return None
    depth = np.where(face,optical,dots)
    bounds = np.quantile(depth[chosen & agrees]/ppm,[.05,.95]).round(3).tolist()
    return dict(section,basis='registered paper and raster confirm a narrow optical fringe',depth_mm=bounds)


def confirm_registered_booklet_sections(audit, material, raster, paper, evidence, colour_ink, ppm):
    """Use independently registered print where the coloured backing shadowed the cut."""
    remaining = []
    confirmed = list(audit.get('confirmed_sections',()))
    for section in audit['unmeasured']:
        side = section['side']
        reads = colour_ink.get(side)
        if reads is None or any(side not in measurements for measurements in (material,raster,paper,evidence)):
            remaining.append(section)
            continue
        columns, chroma, dots, quiet = reads
        start, stop = section['span_px']
        chosen = (columns>=start) & (columns<=stop)
        limit = .50*ppm+1.
        optical = paper[side][1]
        native = raster[side][1]
        fringe = confirmed_booklet_fringe(section,audit,columns,optical,native,dots,quiet,ppm)
        if fringe is not None:
            confirmed.append(fringe)
            continue
        leaf = evidence[side][-1]
        upper = np.full(len(columns),np.nan) if leaf is None else leaf
        # A separate leaf may have a farther optical outline. The observed
        # ridge must corroborate the upper sheet before using its ink.
        layered = np.isfinite(upper) & (upper-optical>=.34*ppm)
        anchors = np.flatnonzero(layered)
        bridge = np.zeros(len(columns),bool)
        if len(anchors)>=2:
            preceding = np.searchsorted(anchors,np.arange(len(columns)),side='right')-1
            previous = anchors[np.maximum(0,preceding)]
            following = anchors[np.minimum(len(anchors)-1,preceding+1)]
            bridge = ((preceding>=0) & (preceding<len(anchors)-1)
                      & (columns[following]-columns[previous]<=6.*ppm)
                      & (abs(upper[following]-upper[previous])<=.16*ppm))
        near_ink = ((chroma>=-limit) & (chroma<=.075*ppm)) | ((dots>=-limit) & (dots<=.075*ppm))
        face = material[side][3]
        ridge = upper[chosen & layered]
        continuous_layer = (len(ridge)>=max(5,.35*chosen.sum())
                            and np.max(ridge)-np.min(ridge)<=.20*ppm)
        related = (np.isnan(optical) | (optical>=-limit) | bridge | layered | continuous_layer)
        more_print = (dots<-limit-.10*ppm) & ((native<-limit) | (face<-limit))
        near = np.logical_or.reduce([(boundary>=-limit)&(boundary<=.075*ppm)
                                     for boundary in (native,upper,optical,face)]) | near_ink
        length = audit['side_lengths'][side]
        corner = min(start,length-1-stop)<=.25*ppm and stop-start<=3.5*ppm
        enough_ink = np.count_nonzero(chosen & near_ink)>=(.25 if corner else .45)*chosen.sum()
        if corner:
            near = near | quiet
        if enough_ink and verified_interval(columns,chosen,near & related & ~more_print,start,stop,ppm):
            confirmed.append(dict(section,basis='registered paper and print confirm the margin in the TIFF'))
        else:
            remaining.append(section)
    status = ('conflict' if any(not entry.get('within_tolerance') for entry in audit['findings'])
              else 'unmeasured' if remaining or audit.get('reason') else 'verified')
    return dict(audit,status=status,unmeasured=remaining,confirmed_sections=confirmed)


def corroborated_margin(columns, pale, ink, selected, start, stop, ppm):
    """Keep good evidence along a blank side when a short shadow interrupts it."""
    known = np.flatnonzero(selected & np.isfinite(pale))
    if stop - start < 30 * ppm or len(known) < 2 or len(known) < .98 * selected.sum():
        return False
    xs = columns[known]
    if xs[0] - start > .45 * ppm or stop - xs[-1] > .45 * ppm:
        return False
    for left, right in zip(known[:-1], known[1:]):
        if right == left + 1:
            continue
        if (columns[right] - columns[left] > 2.45 * ppm or abs(pale[left] - pale[right]) > .19 * ppm
                or ink[left+1:right].any()):
            return False
    return True


def confirm_material(section, measurement, ppm):
    if measurement is None:
        return None
    columns, pale, ink, face, printed = measurement
    start, stop = section['span_px']
    selected = (columns >= start - .09 * ppm) & (columns <= stop + .09 * ppm)
    # Never excuse a strip solely for being narrow or close to a corner.
    # The TIFF must corroborate its face and the absence of omitted ink.
    blank = np.isfinite(pale)
    if verified_interval(columns, selected, blank, start, stop, ppm):
        bounds = pale[selected & blank] / ppm
        return dict(section, basis=BLANK_MARGIN, depth_mm=np.quantile(bounds, [.05,.95]).round(3).tolist())
    if section.get('kind') is None and corroborated_margin(columns, pale, ink, selected, start, stop, ppm):
        bounds = pale[selected & blank] / ppm
        return dict(section, basis=BLANK_SHOULDERS, depth_mm=np.quantile(bounds, [.05,.95]).round(3).tolist())
    inside = (face <= -.075 * ppm) & (face >= -.26 * ppm)
    if (section.get('kind') != 'missing_paper' and
            verified_interval(columns, selected, inside, start, stop, ppm)):
        bounds = face[selected & inside] / ppm
        return dict(section, basis=INSIDE_FACE, depth_mm=np.quantile(bounds, [.05,.95]).round(3).tolist())
    if section.get('kind') == 'retained_backing' and verified_interval(columns, selected, printed, start, stop, ppm):
        return dict(section, basis=RETAINED_PRINT)
    return None


def confirm_raster(section, measurement, material, ppm):
    if measurement is None:
        return None
    columns, first_ink = measurement
    start,stop = section['span_px']
    selected = (columns >= start-.09*ppm) & (columns <= stop+.09*ppm)
    if section.get('kind') == 'retained_backing':
        # An exterior and a patch of pale ink can have the same colour.
        # The registered native raster must start at the cut. The exterior
        # check in raster_entries already requires the backing to be quiet.
        # Do not waive wider strips.
        if (section.get('depth_mm',1.) > .38 or stop-start > 1.15*ppm or material is None
                or not np.array_equal(columns,material[0])):
            return None
        _, _, _, face, _ = material
        at_cut = (-.13*ppm <= first_ink) & (first_ink <= .052*ppm)
        at_cut &= ~np.isfinite(face) | (face <= .052*ppm)
        if verified_interval(columns,selected,at_cut,start,stop,ppm):
            return dict(section,basis=CONFIRMED_RASTER_AT_CUT,
                        depth_mm=(np.quantile(first_ink[selected & at_cut],[.05,.95])/ppm).round(3).tolist())
        return None
    near_cut = (first_ink>=-.22*ppm) & (first_ink<=.085*ppm)
    if verified_interval(columns,selected,near_cut,start,stop,ppm):
        where = first_ink[near_cut & selected]/ppm
        return dict(section,basis=CONFIRMED_RASTER,depth_mm=np.quantile(where,[.05,.95]).round(3).tolist())
    if material is None or not np.array_equal(columns,material[0]):
        return None
    _, pale, ink_before_cut, _, _ = material
    bare_margin = np.isfinite(pale) & ~ink_before_cut & ~np.isfinite(first_ink)
    if (np.count_nonzero(selected & near_cut) >= 3 and np.count_nonzero(selected & bare_margin) >= 3
            and verified_interval(columns,selected,near_cut | bare_margin,start,stop,ppm)):
        return dict(section,basis=CONFIRMED_MIXED)
    return None


def confirm_scanner_paper(section, evidence, ppm):
    if evidence is None or section.get('kind') not in (None,'missing_paper','retained_backing'):
        return None
    columns,trace = evidence
    start,stop = section['span_px']
    selected = (columns>=start-.09*ppm) & (columns<=stop+.09*ppm)
    limit = -.045 if section.get('kind')=='retained_backing' else .036
    at_face = (trace>=-.30*ppm) & (trace<=limit*ppm)
    if verified_interval(columns,selected,at_face,start,stop,ppm):
        bounds = np.quantile(trace[selected & at_face]/ppm,[.05,.95]).round(3).tolist()
        return dict(section,basis=INSIDE_FACE,depth_mm=bounds)
    return None


def confirm_booklet_mixed(section, material, raster, paper, ppm):
    """Cover a continuous edge with compatible readings of different kinds."""
    if section.get('kind') not in (None,'missing_paper') or any(x is None for x in (material,raster,paper)):
        return None
    columns,pale,ink,_,_ = material
    if not np.array_equal(columns,raster[0]) or not np.array_equal(columns,paper[0]):
        return None
    trace = paper[1]
    pattern = raster[1]
    limit = .50*ppm+1.
    close_face = (trace>=-limit) & (trace<=.075*ppm) & ~(pattern<-limit-.10*ppm)
    close_ink = (pattern>=-.38*ppm) & (pattern<=.085*ppm) & ~(trace>.075*ppm) & ~(trace<-limit-.18*ppm)
    blank = np.isfinite(pale) & (pale>=-.66*ppm) & ~ink & ~(pattern<-.22*ppm) & ~(trace>.075*ppm)
    start,stop = section['span_px']
    selected = (columns>=start-.09*ppm) & (columns<=stop+.09*ppm)
    ways = np.array([close_face,close_ink,blank])
    substantial = (ways[:,selected].sum(axis=1)>=3).sum()>=2
    if substantial and verified_interval(columns,selected,np.any(ways,axis=0),start,stop,ppm):
        return dict(section,basis=CONFIRMED_BOOKLET_MIXED)
    return None


def confirm_small_booklet_trim(section, raster, paper, ppm):
    """Check the actual paper-to-cut distance, independently of the shadow."""
    if paper is None or section.get('kind') not in (None,'missing_paper'):
        return None
    columns, physical = paper
    if raster is not None and not np.array_equal(columns,raster[0]):
        return None
    pigment = raster[1] if raster is not None else np.full(len(columns),np.nan)
    start, stop = section['span_px']
    selected = (columns>=start-.09*ppm) & (columns<=stop+.09*ppm)
    # One native pixel of tolerance covers raster rounding at this resolution.
    limit = .50*ppm+1.
    near_face = (physical>=-limit) & (physical<=max(2.,.075*ppm))
    print_agrees = ~np.isfinite(pigment) | (pigment>=-limit-.10*ppm)
    accepted = near_face & print_agrees
    if not verified_interval(columns,selected,accepted,start,stop,ppm):
        return None
    bounds = np.quantile(physical[selected & accepted]/ppm,[.05,.95]).round(3).tolist()
    return dict(section,basis=CONFIRMED_BOOKLET_TRIM,depth_mm=bounds)


def confirm_clear_booklet_edge(section, evidence, raster, paper, ppm):
    """Use exposed print and an independently supported continuous paper face."""
    if evidence is None or section.get('kind') not in (None,'missing_paper'):
        return None
    columns, clear, face, *extras = evidence
    start, stop = section['span_px']
    selected = (columns>=start-.09*ppm) & (columns<=stop+.09*ppm)
    limit = .50*ppm+1.
    near = (clear>=-limit) & (clear<=.075*ppm)
    if verified_interval(columns,selected,near,start,stop,ppm):
        bounds = np.quantile(clear[selected & near]/ppm,[.05,.95]).round(3).tolist()
        return dict(section,basis=CONFIRMED_CLEAR_RASTER,depth_mm=bounds)
    if extras:
        white, fold, *extra = extras
        if len(extra)>5 and extra[-1] is not None:
            leaf = extra[-1]
            confirmed_leaf = confirmed_upper_leaf_interval(columns,leaf,start,stop,ppm)
            if confirmed_leaf is not None:
                bounds = np.quantile(leaf[confirmed_leaf]/ppm,[.05,.95]).round(3).tolist()
                return dict(section,basis=CONFIRMED_UPPER_LEAF,depth_mm=bounds)
        if len(extra)>6 and extra[-2] is not None:
            dots = extra[-2]
            margin = (.22 if section.get('kind') else .45)*ppm
            near = (dots>=-margin) & (dots<=.075*ppm)
            if paper is not None:
                # A measured line inside the PNG would indicate retained
                # backing, even if the native dot signal starts nearby.
                near &= ~(paper[1]>.10*ppm)
            if verified_interval(columns,selected,near,start,stop,ppm):
                bounds = np.quantile(dots[selected & near]/ppm,[.05,.95]).round(3).tolist()
                return dict(section,basis=CONFIRMED_DOT_BOUNDARY,depth_mm=bounds)
        if len(extra)>4:
            lit_trim, blank_shadow = extra[3:5]
            pigment = raster[1] if raster is not None else np.full(len(columns),np.nan)
            physical = paper[1] if paper is not None else np.full(len(columns),np.nan)
            if lit_trim is not None:
                supported = lit_trim & ~(pigment < -limit-.12*ppm)
                supported &= ~((physical < -limit-.12*ppm) | (physical > .11*ppm))
                if verified_interval(columns,selected,supported,start,stop,ppm):
                    return dict(section,basis=CONFIRMED_WHITE_BACKING)
            if blank_shadow is not None:
                supported = np.isfinite(blank_shadow) & ~np.isfinite(pigment) & ~(physical>.08*ppm)
                if verified_interval(columns,selected,supported,start,stop,ppm):
                    bounds = np.quantile(blank_shadow[selected & supported]/ppm,[.05,.95]).round(3).tolist()
                    return dict(section,basis=CONFIRMED_BLANK_SHADOW,depth_mm=bounds)
        if len(extra)>2 and extra[2] is not None:
            overlap = extra[2]
            close = (overlap>=-limit) & (overlap<=.075*ppm)
            if verified_interval(columns,selected,close,start,stop,ppm):
                bounds = np.quantile(overlap[selected & close]/ppm,[.05,.95]).round(3).tolist()
                return dict(section,basis=CONFIRMED_BOOKLET_OVERLAP,depth_mm=bounds)
        native_trace = extra[0] if extra else None
        if native_trace is not None and np.array_equal(columns,native_trace[0]):
            print_edge = native_trace[1]
            printed_inside = (print_edge>=-limit) & (print_edge<=max(1.,.04*ppm))
            if paper is not None:
                supplied = paper[1]
                printed_inside &= ~((supplied > max(2.,.09*ppm)) | (supplied < -limit-.20*ppm))
            if verified_interval(columns,selected,printed_inside,start,stop,ppm):
                measured = np.quantile(print_edge[selected & printed_inside]/ppm,[.05,.95]).round(3).tolist()
                return dict(section,basis=CONFIRMED_NATIVE_RASTER_TRIM,depth_mm=measured)
        if len(extra)>1:
            visible_face = extra[1]
            physical = np.full(len(columns),np.nan) if paper is None else paper[1]
            conflicting = (physical>.25*ppm) | (physical<-limit)
            if verified_interval(columns,selected,visible_face & ~conflicting,start,stop,ppm):
                return dict(section,basis=RETAINED_PRINT)
        points = columns[selected & (fold>=-.35*ppm) & (fold<=.40*ppm)]
        printed = raster is not None and np.any(selected & (raster[1]<-.28*ppm))
        if (len(points)>=max(5,.82*selected.sum()) and not printed and points[0]-start<=.65*ppm
                and stop-points[-1]<=.65*ppm and np.diff(points).max(initial=0)<=.65*ppm):
            return dict(section,basis=CONFIRMED_BOOKLET_FOLD)
        if (stop-start<=28.*ppm and raster is not None
                and verified_interval(columns,selected,white & ~(raster[1]<-.15*ppm),start,stop,ppm)):
            depth = np.where(np.isfinite(clear),clear,raster[1])
            if paper is not None:
                depth = np.where(np.isfinite(paper[1]),paper[1],depth)
            shoulders = [(columns>=start-5.*ppm) & (columns<start), (columns>stop) & (columns<=stop+5.*ppm)]
            support = [depth[part & (depth>=-limit) & (depth<=.075*ppm)] for part in shoulders]
            if all(len(values)>=max(4,.66*part.sum()) for values,part in zip(support,shoulders)):
                if abs(np.median(support[0])-np.median(support[1]))<=.22*ppm:
                    return dict(section,basis=CONFIRMED_BLANK_COLLAR)
    if raster is None or not np.array_equal(columns,raster[0]):
        return None
    print_line = raster[1]
    confirmed = confirms_interval(face,section,ppm)
    if confirmed is None or not (-.50-1./ppm<=confirmed[0]<=confirmed[1]<=-.07):
        return None
    observed = selected & np.isfinite(print_line)
    if observed.sum()<.70*selected.sum():
        return None
    if np.count_nonzero(observed & ((print_line<-limit-.20*ppm) | (print_line>.10*ppm)))>.045*observed.sum():
        return None
    if paper is not None and np.array_equal(columns,paper[0]):
        conflict = (paper[1] < -limit-.20*ppm) | (paper[1] > .11*ppm)
        if np.count_nonzero(conflict & selected)>.045*selected.sum():
            return None
    return dict(section,basis=CONFIRMED_BOOKLET_TRIM,depth_mm=confirmed)


def confirm_small_booklet_corner(section, paper, audit, ppm):
    """Record a measured speck at a corner rather than an unmeasured side."""
    if paper is None or section.get('kind') is not None:
        return None
    side = section['side']
    length = audit.get('side_lengths',{}).get(side,0)
    start, stop = section['span_px']
    if not length or min(stop,length-1-start)>3.5*ppm:
        return None
    end = stop>length/2
    if min(start,length-1-stop)>.25*ppm:
        return None
    turn = SIDES.index(side)
    adjacent = SIDES[(turn+1 if end else turn-1)%4]
    if any(item['side']==adjacent for key in ('findings','unmeasured') for item in audit.get(key,())):
        return None
    columns, depth = paper
    selected = (columns>=start-.085*ppm) & (columns<=stop+.085*ppm)
    measured = depth[selected]
    if len(measured)<5 or not np.isfinite(measured).all():
        return None
    if measured.min()<-.50*ppm or not 0.<measured.max()<=.22*ppm:
        return None
    step = max(1.,float(np.median(np.diff(columns))))
    area = np.sum(np.maximum(0.,measured)+.5)*step/(ppm*ppm)
    if area>.48:
        return None
    return dict(section,basis=CONFIRMED_BOOKLET_CORNER,corner_backing_area_mm2=round(float(area),3))


def confirm_worn_booklet_corner(section, evidence, audit, ppm):
    if evidence is None or len(evidence)<13 or section.get('kind')!='retained_backing':
        return None
    fibres = evidence[-3]
    start,stop = section['span_px']
    length = audit.get('side_lengths',{}).get(section['side'],0)
    if (fibres is None or not length or min(stop,length-1-start)>1.4*ppm
            or stop-start>.62*ppm or section.get('depth_mm',1.)>.42):
        return None
    columns,stock = fibres
    chosen = (columns>=start) & (columns<=stop)
    if verified_interval(columns,chosen,stock,start,stop,ppm):
        return dict(section,basis=CONFIRMED_WORN_CORNER)
    return None


def confirm_booklet_material(audit, measurements, ppm, *, raster=None, paper=None, edge_evidence=None):
    confirmed = list(audit.get('confirmed_sections', ()))
    findings, unmeasured = [], []

    def evidence_for(section):
        side = section['side']
        material = measurements.get(side)
        print_line = None if raster is None else raster.get(side)
        paper_face = None if paper is None else paper.get(side)
        optical = None if edge_evidence is None else edge_evidence.get(side)
        return (confirm_material(section,material,ppm)
                or confirm_raster(section,print_line,material,ppm)
                or confirm_scanner_paper(section,paper_face,ppm)
                or confirm_booklet_mixed(section,material,print_line,paper_face,ppm)
                or confirm_small_booklet_trim(section,print_line,paper_face,ppm)
                or confirm_clear_booklet_edge(section,optical,print_line,paper_face,ppm)
                or confirm_worn_booklet_corner(section,optical,audit,ppm)
                or confirm_small_booklet_corner(section,paper_face,audit,ppm))

    for key, remaining in (('findings', findings), ('unmeasured', unmeasured)):
        for section in audit.get(key, ()):
            evidence = evidence_for(section)
            if evidence:
                confirmed.append(evidence)
                continue
            start, stop = section['span_px']
            length = stop-start
            if section.get('kind') not in (None,'missing_paper') or length<18.*ppm:
                remaining.append(section)
                continue
            # A poorly exposed section of one partial scan should not make
            # the already measured remainder of the side unverified.
            marks = np.linspace(start,stop,round(length/(9.5*ppm))+1).round().astype(int).tolist()
            open_start = None
            portions = []
            for left, right in zip(marks[:-1],marks[1:]):
                full = evidence_for(dict(section,span_px=[left,right]))
                if full is not None or right-left<6.0*ppm:
                    portions.append((left,right,full))
                    continue
                thirds = np.linspace(left,right,4).round().astype(int).tolist()
                portions.extend((a,b,evidence_for(dict(section,span_px=[a,b]))) for a,b in zip(thirds[:-1],thirds[1:]))
            for left,right,measured in portions:
                if measured is None:
                    open_start = left if open_start is None else open_start
                    continue
                if open_start is not None:
                    remaining.append(dict(section,span_px=[open_start,left]))
                    open_start = None
                confirmed.append(measured)
            if open_start is not None:
                remaining.append(dict(section,span_px=[open_start,stop]))
    status = ('conflict' if any(not entry.get('within_tolerance') for entry in findings)
              else 'unmeasured' if unmeasured or audit.get('reason') else 'verified')
    return dict(audit, status=status, findings=findings, unmeasured=unmeasured,
                confirmed_sections=confirmed)


def corner_matte(image, section, measurement, ppm):
    """Follow a small photographed corner against the measured scanner sheet."""
    if measurement is None or section.get('kind') != 'retained_backing':
        return None
    columns, _, _, face, printed = measurement
    turn = SIDES.index(section['side'])
    height, length = np.rot90(image, turn).shape[:2]
    start, stop = section['span_px']
    at_start = stop <= .95 * ppm
    if not at_start and length - 1 - start > .95 * ppm:
        return None
    if not at_start:
        columns, face, printed = length - 1 - columns[::-1], face[::-1], printed[::-1]
    positive = np.isfinite(face) & (face > .035 * ppm) & (columns <= .95 * ppm)
    if positive.sum() < 2:
        return None
    end = np.flatnonzero(positive)[-1] + 1
    if (end >= len(face) or columns[0] > .18 * ppm or columns[end] > 1.16 * ppm
            or not positive[:end].all() or printed[:max(1,end-1)].any()
            or not np.isfinite(face[end]) or face[end] > 0
            or np.max(face[:end]) > .48 * ppm):
        return None
    stop = int(columns[end]) + 1
    outline = np.interp(np.arange(stop), columns[:end+1], face[:end+1])
    outline = cv.GaussianBlur(outline[None], (3,1), .55)[0]
    colour = np.rot90(image, turn)
    if not at_start:
        colour = colour[:,::-1]
    before = colour[:,:stop,3] if image.shape[2]==4 else np.full((height,stop),255,np.uint8)
    if not (before>=128).any(axis=0).all():
        return None
    top = (before>=128).argmax(axis=0)
    alpha = np.uint8(np.rint(255. * np.clip(np.arange(height)[:,None]-top-outline[None]+.75, 0, 1)))
    reach = min(height,int(top.max())+round(.60*ppm)+2)
    lab = cv.cvtColor(colour[:reach,:stop,:3],cv.COLOR_BGR2LAB).astype(np.float32)
    removing = (alpha[:reach]<128) & (before[:reach]>=128)
    hues = lab[:,:,1:][removing]
    if len(hues) < 3 or np.quantile(np.linalg.norm(hues-np.median(hues,axis=0),axis=1),.95) > 5.3:
        return None
    fixed = image.copy() if image.shape[2]==4 else cv.cvtColor(image,cv.COLOR_BGR2BGRA)
    rim = np.rot90(fixed, turn)[:,:,3]
    if not at_start:
        rim = rim[:,::-1]
    np.minimum(rim[:,:stop],alpha,out=rim[:,:stop])
    return fixed

