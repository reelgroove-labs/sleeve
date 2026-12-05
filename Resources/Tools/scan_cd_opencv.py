"""Call the Codex crop routines on unmodified scan pixels (CD route only)."""
import struct

import cv2
import numpy as np


def crop(path, part, fmt, dpi):
    if not dpi or not fmt.startswith('cd'):
        return None
    if part in ('cd', 'cd1', 'cd2'):
        import cd_uitsnijden
        cut = lambda source: cd_uitsnijden.crop_disc(source, dpi)[0]
        kind = 'disc'
    elif fmt == 'cd-cardsleeve' and part in ('front', 'back', 'insert'):
        # Grouping identifies the second card face as the insert slot.
        import kartonnen_single
        cut = lambda source: kartonnen_single.crop_card(source, dpi, .5)[0]
        kind = 'cardsleeve'
    elif fmt in ('cd', 'cd-maxi', 'cd-maxi-inside', 'cd-slimjewel') and part in ('front', 'insert'):
        if part == 'front':
            import hoesje_uitsnijden
            cut = lambda source: hoesje_uitsnijden.crop_cover(source, dpi, maxi_front=True)[0]
            kind = 'maxi front'
        else:
            import maxi_single_insert
            cut = lambda source: maxi_single_insert.crop_insert(source, dpi, .5)[0]
            kind = 'maxi insert'
    else:
        return None
    source = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if source is None or source.ndim != 3 or source.shape[2] != 3 or source.dtype not in (np.uint8, np.uint16):
        return None
    image = cut(source)
    w, h = np.array(image.shape[1::-1])*25.4/dpi
    # In automatic packaging mode the notches and measured size must both
    # agree before replacing the crop for a conventional jewel-case part.
    if kind == 'maxi front' and not (149 <= w <= 173 and 114 <= h <= 129):
        return None
    if kind == 'maxi insert' and not (123 <= w <= 139 and 113 <= h <= 129):
        return None
    if kind == 'cardsleeve' and not (115 <= w <= 132):
        return None
    if kind == 'disc' and not (111 <= w <= 123 and 111 <= h <= 123):
        return None
    return image, kind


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
