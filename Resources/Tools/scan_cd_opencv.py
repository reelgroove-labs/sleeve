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
    if not (disc or card or maxi or jewel):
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
    if disc:
        import cd_uitsnijden
        image = cd_uitsnijden.crop_disc(source, dpi)[0]
        if all(111 <= pixels * 25.4 / dpi <= 123 for pixels in image.shape[:2]):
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
                result = crop_maxi(source, part, dpi)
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


def crop_maxi(source, part, dpi):
    # Confirm the packaging geometrically before using the maxi crop.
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
