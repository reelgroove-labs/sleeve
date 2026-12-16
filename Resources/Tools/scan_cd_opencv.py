"""Call the Codex crop routines on unmodified scan pixels (CD route only)."""
import struct

import cv2
import numpy as np


def crop(path, part, fmt, dpi):
    if not dpi or not fmt.startswith('cd'):
        return None
    disc = part in ('cd', 'cd1', 'cd2')
    card = fmt == 'cd-cardsleeve' and part in ('front', 'back', 'insert')
    maxi = fmt in ('cd', 'cd-maxi', 'cd-maxi-inside', 'cd-slimjewel') and part in ('front', 'insert')
    jewel = fmt in ('cd', 'cd-slimjewel') and (
        part in ('front', 'insert', 'back', 'inlay', 'booklet') or part.startswith('booklet_')
    )
    foldout = fmt == 'cd-foldout' and part == 'outside'
    if not (disc or card or maxi or jewel or foldout):
        return None
    source = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if (jewel and source is not None and source.ndim == 3
            and source.shape[2] == 4 and source.dtype in (np.uint8, np.uint16)):
        alpha = source[:, :, 3]
        opaque = np.iinfo(source.dtype).max
        if alpha.min() == opaque:
            source = cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        elif (part in ('back', 'inlay') and min(alpha.shape) > 8
              and alpha[2:-2, 2:-2].min() == opaque):
            # Photo editors can leave a few transparent pixels at the scan
            # frame. Use a confirmed full tray outline only when the cubic
            # sampling footprint stays clear of that frame.
            from jewelcase_uitsnijden import crop_tight_jewel_paper
            tray = crop_tight_jewel_paper(cv2.cvtColor(source, cv2.COLOR_BGRA2BGR), dpi, part,
                                         frame_guard=4)
            if tray is not None:
                image, notes = tray
                return image, 'jewelcase paper', notes
    if source is None or source.ndim != 3 or source.shape[2] != 3 or source.dtype not in (np.uint8, np.uint16):
        return None
    if foldout:
        image = crop_dark_maxi(source, dpi, folded=True)
        if image is not None:
            return image, 'folded paper outside'
        return None
    if disc:
        import cd_uitsnijden
        spindle = {}
        try:
            image = cd_uitsnijden.crop_disc(source, dpi, hole_audit=spindle)[0]
        except ValueError:
            image = cd_uitsnijden.dark_print_on_light_backing(source, dpi)
            if image is None:
                raise
            return image, 'disc'
        if all(111 <= pixels * 25.4 / dpi <= 123 for pixels in image.shape[:2]):
            if spindle:
                notes = []
                if spindle['status'] == 'conflict':
                    notes.append('the CD centre hole disagrees with a second measurement of the spindle wall')
                return image, 'disc', notes, spindle
            return image, 'disc'
    elif card:
        import kartonnen_single
        notes = []
        image = kartonnen_single.crop_card(source, dpi, .5, notes=notes)[0]
        if 115 <= image.shape[1] * 25.4 / dpi <= 132:
            return (image, 'cardsleeve', notes) if notes else (image, 'cardsleeve')
    else:
        if maxi:
            try:
                result = crop_maxi(source, part, dpi, compact=fmt in ('cd-maxi', 'cd-maxi-inside'))
            except ValueError:
                if not jewel:
                    raise
            else:
                if result is not None:
                    return result
        if jewel:
            from jewelcase_uitsnijden import crop_paper_with_edge_check, crop_tight_jewel_paper, crop_tight_tray_card
            try:
                image, notes = crop_paper_with_edge_check(source, dpi, .5)
                # The standard booklet starts at 117 mm. Allow the 1 mm total
                # inset and 1 mm of tolerance, but review smaller front panels.
                if (part == 'front' or part == 'booklet' or part.startswith('booklet_')) and min(image.shape[:2]) * 25.4 / dpi < 115:
                    notes.append('the cut is shorter than 115 mm on one side; check whether it follows the print instead of the paper')
                return (image, 'jewelcase paper', notes) if notes else (image, 'jewelcase paper')
            except ValueError:
                tight = crop_tight_jewel_paper(source, dpi, part)
                if tight is not None:
                    image, notes = tight
                    return image, 'jewelcase paper', notes
                tray = crop_tight_tray_card(source, dpi) if part == 'back' else None
                if tray is not None:
                    image, uncertain = tray
                    return image, 'jewelcase paper', ([
                        'a tray-card edge reaches the scan boundary or could not be confirmed; the spine area was retained'
                    ] if uncertain else [])
    return None


def crop_maxi(source, part, dpi, *, compact=False):
    # Confirm the packaging geometrically before using the maxi crop.
    dark = crop_dark_maxi(source, dpi)
    if dark is not None:
        return dark, f'maxi {part} (dark scanner background)'
    if compact:
        confirmed = crop_compact_coloured_maxi(source, part, dpi)
        if confirmed is not None:
            return confirmed, f'maxi {part} (measured coloured backing)'
    if part == 'front':
        import hoesje_uitsnijden
        image = hoesje_uitsnijden.crop_cover(source, dpi, maxi_front=True)[0]
        kind = 'maxi front'
        width, height = (149, 173), (114, 129)
    else:
        import maxi_single_insert
        image = maxi_single_insert.crop_insert(source, dpi, .5)[0]
        kind = 'maxi insert'
        width, height = (123, 139), (113, 129)
    w, h = np.array(image.shape[1::-1])*25.4/dpi
    if width[0] <= w <= width[1] and height[0] <= h <= height[1]:
        return image, kind
    return None



def crop_compact_coloured_maxi(source, part, dpi):
    """Use a corroborated, complete sheet outline before a generic paper crop."""
    from hoesje_uitsnijden import crop_cover, maxi_front_rotation
    from scan_cd_sheet import compact_maxi_outline

    height, width = source.shape[:2]
    long, short = sorted((width * 25.4 / dpi, height * 25.4 / dpi), reverse=True)
    if not (124 <= long <= 180 and 115 <= short <= 145):
        return None
    paper = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE) if width > height else source
    height, width = paper.shape[:2]
    scale = min(1., 1280 / height)
    preview = cv2.resize(paper, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    if preview.dtype != np.uint8:
        preview = np.rint(preview.astype(np.float32) * (255 / np.iinfo(preview.dtype).max)).astype(np.uint8)
    measured = compact_maxi_outline(preview, dpi * scale / 25.4)
    if measured is None or measured[0] != part:
        return None
    _, _, contour = measured
    mask = np.zeros(preview.shape[:2], np.uint8)
    cv2.fillPoly(mask, [contour], 255)
    try:
        rotation = maxi_front_rotation(mask)
        if part == 'insert':
            rotation = (rotation + 180) % 360
        points = cv2.approxPolyDP(contour, max(.6, dpi * scale / 25.4 * .12), True).reshape(-1, 2)
        guide = dict(contour=points / (np.array(preview.shape[1::-1]) - 1), rotatie=rotation,
                     maxi_inkepingen='links' if part == 'front' else 'rechts')
        return crop_cover(paper, dpi, guide=guide)[0]
    except (ValueError, cv2.error):
        return None


def source_fold_joint(gray, inverse, x, cut, side, left, right, y_bounds, ppm):
    """Fit the short join only where two paper levels and a crease agree."""
    offsets = np.arange(-round(ppm), round(1.3*ppm)+1, dtype=np.float32)
    xx = np.broadcast_to(x, (len(offsets), len(x)))
    yy = cut + side * offsets[:, None]
    def sample(xx, yy):
        sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
        sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
        return cv2.remap(gray, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    band = sample(xx, yy)
    # Paper followed by dark scanner backing, seen directly in the raw scan.
    crossings = ((band[2:-4] > 65) & (band[:-6] > 90) &
                 (band[3:-3] <= 65) & (band[5:-1] < 55) & (band[6:] < 55))
    valid = crossings.any(axis=0)
    if valid.mean() < .90:
        return None
    depth = cut + side*(offsets[2:-4][crossings.argmax(axis=0)] + .5)
    ends = max(3, round(ppm))
    levels = []
    for line, section in ((left, slice(ends//2, 2*ends)), (right, slice(-2*ends, -ends//2))):
        good = valid[section]
        if good.mean() < .85:
            return None
        dist = (depth - line)[section][good]
        margin = np.median(dist)
        if not .1*ppm <= side*margin <= .8*ppm or np.percentile(abs(dist-margin), 85) > .12*ppm:
            return None
        levels.append(line + margin)
    height = levels[1] - levels[0]
    if np.min(abs(height)) < .20*ppm or np.max(abs(height)) > 1.4*ppm or np.ptp(height) > .12*ppm:
        return None
    fraction = (depth - levels[0])/height
    # Fit a two-level change point, then require close support on each side.
    loss = np.clip(fraction, 0., 1.)
    cost = np.cumsum(np.where(valid, loss, 0)) + np.cumsum(np.where(valid, 1-loss, 0)[::-1])[::-1]
    k = int(np.argmin(cost))
    if k < ends or len(x)-k <= ends:
        return None
    half = max(2, round(.46*ppm))
    # Use local plateaus to distinguish a short fold join from a long bevel.
    # The paper can drift slightly between the old endpoints and the crease.
    for i, section in enumerate((slice(max(0,k-2*ends), k-half),
                                 slice(k+half, min(len(x),k+2*ends)))):
        good = valid[section]
        if good.mean() < .8:
            return None
        delta = (depth - levels[i])[section][good]
        if abs(np.median(delta)) > .2*ppm:
            return None
        levels[i] = levels[i] + np.median(delta)
    height = levels[1] - levels[0]
    if np.min(abs(height)) < .20*ppm or np.max(abs(height)) > 1.4*ppm:
        return None
    fraction = (depth - levels[0])/height
    for section, level in ((slice(k-ends,k-half), 0), (slice(k+half,k+ends), 1)):
        sel = valid[section]
        if sel.mean() < .8 or np.percentile(abs(fraction[section][sel]-level), 80) > .25:
            return None
    # A true fold leaves a narrow trough through the sheet at this change.
    # Allow sub-millimetre drift of the crease from one end to the other.
    ys = np.linspace(y_bounds[0] + 3*ppm, y_bounds[1] - 3*ppm, 29)[:, None]
    xs = x[k] + np.arange(-round(2*ppm), round(2*ppm)+1)[None, :]
    strip = sample(np.broadcast_to(xs, (len(ys),xs.shape[1])), np.broadcast_to(ys, (len(ys),xs.shape[1]))).astype(float)
    flank = max(2, round(.40*ppm))
    trough = np.minimum(strip[:, :-2*flank], strip[:, 2*flank:]) - strip[:, flank:-flank]
    # The crease and the outline may meet on opposite edges of a rounded fold lip.
    near = abs(xs[0,flank:-flank] - x[k]) <= .55*ppm
    supported = np.max(trough[:,near], axis=1) >= 9
    if min(np.mean(t) for t in np.array_split(supported, 3)) < .60:
        return None
    close = np.arange(k-ends,k+ends)
    a = close[(valid[close]) & (fraction[close] <= .20)]
    b = close[(valid[close]) & (fraction[close] >= .80)]
    if not len(a) or not len(b):
        return None
    begin, end = a[-1], b[0]
    if begin >= end or x[end] - x[begin] > .85*ppm:
        return None
    # Never carry the cut beyond the original paper on the rising face.
    candidate = np.where(x < x[begin], left, np.where(x > x[end], right,
                         np.interp(x, (x[begin], x[end]), (left[begin], right[end]))))
    recovered = side*(candidate-cut) > .25
    if np.any((side*(depth-candidate))[valid & recovered] < 0):
        return None
    return ((x[begin], left[begin]), (x[end], right[end]))


def refit_folded_joints(small, polygon, scale, pose, ppm):
    """Keep long faces straight and preserve a measured change at a fold."""
    points = polygon.astype(float)*scale
    bounds = points[:,1].min(), points[:,1].max()
    inverse = cv2.invertAffineTransform(pose)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    additions = {}
    for i, p in enumerate(points):
        q = points[(i+1) % len(points)]
        previous, after = points[i-1], points[(i+2) % len(points)]
        reverse = q[0] < p[0]
        if reverse:
            previous, p, q, after = after, q, p, previous
        dx, dy = q - p
        if not (2*ppm < dx < 18*ppm and .18*ppm <= abs(dy) <= 1.5*ppm):
            continue
        if min(p[0]-previous[0], after[0]-q[0]) < 2*ppm:
            continue
        slopes = (p[1]-previous[1])/(p[0]-previous[0]), (after[1]-q[1])/(after[0]-q[0])
        if max(map(abs, slopes)) > .035:
            continue
        side = 1 if p[1] > np.mean(bounds) else -1
        if abs(p[1]-bounds[int(side>0)]) > 3*ppm:
            continue
        x = np.arange(np.floor(p[0]-ppm), np.ceil(q[0]+ppm)+1)
        left = p[1] + slopes[0]*(x-p[0])
        right = q[1] + slopes[1]*(x-q[0])
        cut = np.where(x<p[0], left, np.where(x>q[0], right, np.interp(x,(p[0],q[0]),(p[1],q[1]))))
        joint = source_fold_joint(gray, inverse, x, cut, side, left, right, bounds, ppm)
        if joint and p[0] < joint[0][0] < joint[1][0] < q[0]:
            additions[i] = np.asarray(joint[::-1] if reverse else joint) / scale
    if not additions:
        return polygon
    return np.concatenate([np.vstack((pt, additions[i])) if i in additions else pt[None,:]
                           for i, pt in enumerate(polygon)]).astype(polygon.dtype)


def crop_dark_maxi(source, dpi, *, folded=False):
    from scan_cd_sheet import foldout_outline, dark_maxi_outline, dark_maxi_profile

    ppm = dpi / 25.4
    height, width = source.shape[:2]
    long, short = sorted((width/ppm, height/ppm), reverse=True)
    long_range = (258, 330) if folded else (149, 180)
    if not (long_range[0] <= long <= long_range[1] and 113 <= short <= 150):
        return None
    scale = min(1., 15 / ppm)
    small = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if small.dtype == np.uint16:
        small = (small >> 8).astype(np.uint8)
    found = (foldout_outline if folded else dark_maxi_outline)(small, scale * ppm)
    if found is None:
        return None
    profiles = dark_maxi_profile(found, scale * ppm)
    if (np.abs(profiles) > .6).sum() < 8:
        return None
    _, contour, center, angle = found
    # Fit straight segments to the detected silhouette. The tolerance is
    # smaller than a physical notch and larger than paper grain and halftone.
    measured_ppm = scale * ppm
    outline = cv2.approxPolyDP(contour, .30 * measured_ppm, True)
    mask = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(mask, [outline], 255)
    inset = max(1, round(.34 * measured_ppm))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*inset+1, 2*inset+1)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(outer, max(.7, .12 * measured_ppm), True).astype(np.float32) / scale
    pose = cv2.getRotationMatrix2D(tuple(np.asarray(center) / scale), angle, 1)
    polygon = cv2.transform(polygon, pose).reshape(-1, 2)
    if folded:
        small_pose = cv2.getRotationMatrix2D(center, angle, 1)
        polygon = refit_folded_joints(small, polygon, scale, small_pose, measured_ppm)
    start = np.floor(polygon.min(axis=0)).astype(int)
    end = np.ceil(polygon.max(axis=0)).astype(int)
    size = tuple((end - start + 1).tolist())
    pose[:, 2] -= start
    pixels = cv2.warpAffine(source, pose, size, flags=cv2.INTER_CUBIC)
    alpha = np.zeros(pixels.shape[:2], np.uint8)
    points = np.rint((polygon - start) * 16).astype(np.int32)
    cv2.fillPoly(alpha, [points], 255, cv2.LINE_AA, shift=4)
    if pixels.dtype == np.uint16:
        alpha = alpha.astype(np.uint16) * 257
    result = cv2.cvtColor(pixels, cv2.COLOR_BGR2BGRA)
    result[..., 3] = alpha
    return result

def rotate_disc(image, clockwise):
    """Rotate once around the rendered disc, in premultiplied alpha."""
    mask = (image[:,:,3]>0).astype(np.uint8)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    (cx,cy), radius = cv2.minEnclosingCircle(max(contours,key=cv2.contourArea))
    size = int(np.ceil(2*radius))+4
    matrix = cv2.getRotationMatrix2D((cx,cy),-clockwise,1.)
    matrix[:,2] += (size/2-cx,size/2-cy)
    maximum = np.iinfo(image.dtype).max
    premultiplied = image.astype(np.float32)
    premultiplied[:,:,:3] *= premultiplied[:,:,3:]/maximum
    result = cv2.warpAffine(premultiplied,matrix,(size,size),flags=cv2.INTER_CUBIC,borderValue=(0,0,0,0))
    result = np.clip(result,0,maximum)
    alpha = result[:,:,3:]
    rgb = np.where(alpha>0,result[:,:,:3]*maximum/np.maximum(alpha,1e-3),0)
    return np.dstack((np.clip(rgb,0,maximum),alpha)).round().astype(image.dtype)


def write_png(path, image, dpi):
    """Keep 8/16-bit pixels and RGB under the transparent alpha mask."""
    from scan_icc import _chunk

    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError('Could not encode the scanned pixels')
    data = memoryview(encoded)
    ppm = round(dpi/.0254)
    with open(path, 'wb') as output:
        output.write(data[:33])
        output.write(_chunk(b'pHYs', struct.pack('>IIB', ppm, ppm, 1)))
        output.write(data[33:])
