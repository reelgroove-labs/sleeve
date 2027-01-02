"""Recognize and crop a single folded maxi panel from its measured paper edges."""
import csv
import io
import os
from cd_ocr.location import word_reader
import subprocess
import sys

import cv2 as cv
import numpy as np


class NeutralBacking(ValueError):
    """The coloured-paper detector must defer to the luminance measurement."""


def white_side_limit(image):
    # Look for one continuous edge across the neutral scanner lid. The raw
    # preview distinguishes the paper edge from the more diffuse lid shadow.
    width = image.shape[1]
    reach = min(round(.12*width), image.shape[0]//3)
    lab = cv.cvtColor(image[:reach], cv.COLOR_BGR2LAB).astype(np.float32)
    filtered = cv.GaussianBlur(lab, (0, 0), sigmaX=max(2., .003*width), sigmaY=.85)
    change = filtered[5:]-filtered[:-5]
    strength = np.linalg.norm(change, axis=2)
    columns = np.arange(round(.07*width), round(.93*width), max(1, round(width/300)))
    slopes = np.linspace(-.025, .025, 41)
    intercepts = np.arange(8, reach-10)
    rows = np.rint(intercepts[None, :, None]+slopes[:, None, None]*(columns-width/2)).astype(int)
    valid = (rows >= 3) & (rows < reach-4)
    rows = np.clip(rows, 3, reach-5)
    raw = strength[rows-2, columns]
    recovery = np.maximum(0, change[rows-2, columns, 0])
    scores = (np.minimum(22, raw)+.35*np.minimum(22, recovery))*valid
    best = np.unravel_index(scores.mean(axis=2).argmax(), scores.shape[:2])
    supporting = raw[best] >= 3.2
    if supporting.mean() < .46 or min(chunk.mean() for chunk in np.array_split(supporting, 4)) < .20:
        raise ValueError('De papierrand langs het witte deel is onvoldoende zichtbaar.')
    return intercepts[best[1]]+slopes[best[0]]*(np.arange(width)-width/2)


def paper_seed(image):
    height, width = image.shape[:2]
    scale = min(1.,1200/max(height,width))
    small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    lab = cv.cvtColor(small, cv.COLOR_BGR2LAB).astype(np.float32)
    chroma = lab[:, :, 1:]
    border = round(.024*min(chroma.shape[:2]))
    last_row, last_column = lab.shape[0]-border, lab.shape[1]-border
    corners = [lab[y:y+border, x:x+border].reshape(-1, 3)
               for y, x in ((0, 0), (0, last_column), (last_row, last_column), (last_row, 0))]
    corner_colours = np.array([np.median(zone, axis=0) for zone in corners])
    backing = np.median(np.concatenate(corners)[:, 1:], axis=0)
    white_side = None
    if max(np.linalg.norm(corner_colours[:, 1:]-backing, axis=1)) > 5:
        white = (corner_colours[:, 0] > 232) & (np.linalg.norm(corner_colours[:, 1:]-128, axis=1) < 6)
        sides = np.flatnonzero(white & np.roll(white, -1))
        if white.sum() != 2 or len(sides) != 1:
            raise ValueError('De hoeken bevestigen geen herkenbare gemengde scanachtergrond.')
        coloured = corner_colours[~white, 1:]
        if np.linalg.norm(coloured[0]-coloured[1]) > 5:
            raise ValueError('De gekleurde hoeken van de scan verschillen te veel.')
        backing = np.median(coloured, axis=0)
        white_side = int(sides[0])
    if np.linalg.norm(backing-128) < 11:
        raise NeutralBacking('Het omringende scanpapier heeft onvoldoende kleurcontrast.')
    foreground = (np.linalg.norm(chroma-backing,axis=2)>8).astype(np.uint8)
    if white_side is not None:
        limit = white_side_limit(np.rot90(image, white_side))
        rotated = np.rot90(foreground, white_side)
        sampled = np.interp(np.arange(rotated.shape[1])/scale, np.arange(len(limit)), limit)*scale
        rows = np.arange(rotated.shape[0])[:, None]
        rotated[rows < sampled] = 0
        # A few rows of the lid can extend past the estimated white edge.
        # Seed the corners from the two paper sides measured against colour.
        section = rotated[round(.18*rotated.shape[0]):round(.65*rotated.shape[0])]
        left = np.median((section != 0).argmax(axis=1))
        right = rotated.shape[1]-1-np.median((section[:, ::-1] != 0).argmax(axis=1))
        if min(left, rotated.shape[1]-right-1) < 3 or right-left < .55*rotated.shape[1]:
            raise ValueError('De gekleurde zijstroken bevestigen de papierhoeken onvoldoende.')
        columns = np.arange(rotated.shape[1])
        outside = (columns < left-6) | (columns > right+6)
        rotated[(rows < sampled+round(.025*rotated.shape[0])) & outside] = 0
    foreground = cv.morphologyEx(foreground,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    foreground = cv.morphologyEx(foreground,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(foreground)
    if count<2:
        raise ValueError('Geen los papieren voorwerp gevonden.')
    label = 1+np.argmax(stats[1:,cv.CC_STAT_AREA])
    x, y, w, h, area = stats[label]
    if area < .45*foreground.size or min(x,y,foreground.shape[1]-x-w,foreground.shape[0]-y-h)<3:
        raise ValueError('De buitenrand is niet rondom vrij van de scanrand.')
    contours,_=cv.findContours((labels==label).astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    contour = max(contours,key=cv.contourArea).astype(np.float32) / scale
    return contour, white_side is not None


def upright_score(image):
    scale = min(1.,1450/max(image.shape[:2]))
    image = cv.resize(image,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    ok,encoded = cv.imencode('.png',image)
    if not ok:
        raise ValueError('De oriëntatiepreview kon niet worden gemaakt.')
    executable = word_reader()
    if executable is None:
        return 0.
    recognized = subprocess.run([executable, 'stdin', 'stdout', '--psm', '11', 'tsv'],
                                input=encoded.tobytes(),capture_output=True,check=True,timeout=25)
    words = csv.DictReader(io.StringIO(recognized.stdout.decode()),delimiter='\t')
    return sum(sum(c.isalpha() for c in row['text']) * float(row['conf'])
               for row in words if row.get('text') and float(row['conf'])>=59)


def flap_barcodes(path):
    """Read codes on the outer quarter of a compact, horizontal maxi scan."""
    image = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        return ()
    if image.shape[0] > image.shape[1]:
        image = cv.rotate(image, cv.ROTATE_90_CLOCKWISE)
    width = image.shape[1]
    detector = cv.barcode_BarcodeDetector()
    decoded = []
    for band in (image[:, :width//4], image[:, -width//4:]):
        upright = cv.rotate(band, cv.ROTATE_90_COUNTERCLOCKWISE)
        found, codes, kinds, _ = detector.detectAndDecodeWithType(upright)
        if found:
            decoded.extend(code for code,kind in zip(codes,kinds) if code and kind in ('EAN_8','EAN_13','UPC_A','UPC_E'))
    return decoded


def barcode_flap_orientation(cut):
    # A folded maxi front places the barcoded flap on the narrow end. Only
    # use that convention when the physical outline and a decoded EAN agree.
    height, width = cut.shape[:2]
    ink = np.count_nonzero(cut[:, :, 3] > 127, axis=0)
    left = np.median(ink[round(.04*width):round(.16*width)])
    right = np.median(ink[round(.84*width):round(.96*width)])
    if abs(left-right) < .009*height:
        raise ValueError('De leesrichting is niet eenduidig gemeten.')
    upright = cut if left < right else cv.rotate(cut, cv.ROTATE_180)
    flap_width = round(.23*width)
    flap = cv.rotate(upright[:, :flap_width, :3], cv.ROTATE_90_COUNTERCLOCKWISE)
    detector = cv.barcode_BarcodeDetector()
    for scale in (.4, 1.):
        preview = cv.resize(flap, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        found, codes, kinds, _ = detector.detectAndDecodeWithType(preview)
        if found and any(code and kind in ('EAN_8', 'EAN_13', 'UPC_A', 'UPC_E')
                         for code, kind in zip(codes, kinds)):
            return upright
    raise ValueError('De leesrichting is niet eenduidig gemeten.')


def white_paper_seed(image, ppm):
    """Find a provisional envelope on an evenly pale scan background."""
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    border = max(3, round(.46*ppm))
    corners = [lab[y:y+border, x:x+border].reshape(-1, 3)
               for y in (0, h-border) for x in (0, w-border)]
    levels = np.array([np.median(corner, axis=0) for corner in corners])
    backing = np.median(levels, axis=0)
    if backing[0] < 235 or np.linalg.norm(backing[1:]-128) > 8:
        raise ValueError('De scan heeft geen neutraal witte achtergrond.')
    if np.max(np.linalg.norm(levels-backing, axis=1)) > 6:
        raise ValueError('De lichte achtergrond verschilt te veel tussen de hoeken.')
    distance = np.linalg.norm(lab-backing, axis=2)
    gap = max(3, round(.42*ppm) | 1)
    foreground = cv.morphologyEx(np.uint8(distance > 3.5), cv.MORPH_CLOSE,
                                np.ones((gap, gap), np.uint8))
    contours, _ = cv.findContours(foreground, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('De lichte scan heeft geen meetbaar papiercontour.')
    contour = max(contours, key=cv.contourArea)
    x, y, width, height = cv.boundingRect(contour)
    clearance = min(x, y, w-x-width, h-y-height)
    if clearance < .42*ppm:
        raise ValueError('De lichte papierrand is onvolledig of raakt de scanrand.')
    area = cv.contourArea(contour)
    if area < .83*width*height:
        # On nearly white print the connected outline can lose large patches.
        # Accept the envelope as a seed only. Each cut still needs evidence
        # from the scan, including the two notches.
        hull = cv.convexHull(contour)
        if area < .65*width*height or cv.contourArea(hull) < .91*width*height:
            raise ValueError('De lichte scan heeft onvoldoende bewijs voor een volledige papieromtrek.')
        contour = hull
    return contour.astype(np.float32)


def repair_white_seed(alpha, ppm):
    # Pale parts of the print can make holes in this positional reference.
    # The final edge fit still measures the original TIFF independently.
    for turn in range(4):
        view = np.rot90(alpha, turn)
        depth = view.argmax(axis=0)
        # A binary contour has value 255 throughout its filled interior.
        for column in np.flatnonzero(depth > 3.1*ppm):
            view[:depth[column], column] = 255


def seed_image(image, *, white_ppm=None):
    if white_ppm is None:
        contour, mixed = paper_seed(image)
    else:
        contour, mixed = white_paper_seed(image, white_ppm), False
    width,height = image.shape[1],image.shape[0]
    center, _, orientation = cv.minAreaRect(contour)
    angle = (orientation+45)%90-45
    if abs(angle) > 5:
        raise ValueError('De positie van de papierrand is te schuin voor deze proef.')
    pad = round(.05*max(width,height))
    trans = cv.getRotationMatrix2D(center,angle,1)
    trans[:,2] += pad
    transformed = cv.transform(contour,trans)
    aligned = cv.warpAffine(image,trans,(width+2*pad,height+2*pad),flags=cv.INTER_CUBIC)
    x, y, w, h = cv.boundingRect(transformed)
    alpha=np.zeros((h,w),np.uint8)
    cv.fillPoly(alpha,[np.round(transformed[:,0]-(x,y)).astype(np.int32)],255)
    if white_ppm is not None:
        repair_white_seed(alpha, white_ppm)
    cut = np.dstack((aligned[y:y+h,x:x+w],alpha))
    if h>w:
        cut=cv.rotate(cut,cv.ROTATE_90_CLOCKWISE)
    reverse=cv.rotate(cut,cv.ROTATE_180)
    score = upright_score(cut[:, :, :3])
    reverse_score = upright_score(reverse[:, :, :3])
    if max(score,reverse_score)<140 or min(score,reverse_score)>.85*max(score,reverse_score):
        return barcode_flap_orientation(cut), mixed, "barcoded flap"
    return (cut if score>reverse_score else reverse), mixed, "printed text"


def _panel_fit(image, details, dpi, square):
    """Resolve the panel from its size and the physical end of both notches."""
    width, height = (pixels * 25.4 / dpi for pixels in image.shape[1::-1])
    if not 113 <= height <= 129:
        return None, False
    if 149 <= width <= 173:
        part = 'front'
    elif 123 <= width <= 139 or (square and 114 <= width <= 128):
        part = 'insert'
    else:
        return None, False
    # The lower edge is measured from right to left. Ambiguous or
    # one-sided notches cannot overrule the text reading.
    top = set(details['edges']['top']['ends'])
    bottom = set(details['edges']['bottom']['ends'])
    if top == {'start'} and bottom == {'end'}:
        return part, part == 'front'
    if top == {'end'} and bottom == {'start'}:
        return part, part == 'insert'
    return None, False


def scanned_panel(source, dpi):
    if source is None or source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        return None
    short, long = sorted(pixel * 25.4 / dpi for pixel in source.shape[:2])
    if not (115 <= short <= 155 and 124 <= long <= 190):
        return None
    try:
        from scan_loose_maxi_geometry import crop_to_measured_edges
        white = False
        try:
            seed, mixed, upright = seed_image(source)
        except NeutralBacking:
            white = True
            seed, mixed, upright = seed_image(source, white_ppm=dpi/25.4)
        seed_width, seed_height = (pixels * 25.4 / dpi for pixels in seed.shape[1::-1])
        square = 115 <= min(seed_width, seed_height) <= max(seed_width, seed_height) <= 128 and abs(seed_width-seed_height) <= 3

        def measure(candidate):
            return crop_to_measured_edges(source, candidate, dpi, mixed_backing=mixed,
                                          near_corner=square, white_backing=white)

        image, details = measure(seed)
        part, aligned = _panel_fit(image, details, dpi, square)
        if part is None:
            return None
        if not aligned:
            if part == 'front':
                rotated = barcode_flap_orientation(seed)
                if rotated is seed:
                    return None
                upright = 'barcoded flap'
            elif upright == 'printed text':
                rotated = cv.rotate(seed, cv.ROTATE_180)
                upright = 'paired insert notches'
            else:
                return None
            # Refit from the original scan, not from already inset pixels.
            # The second fit must independently confirm the same panel.
            image, details = measure(rotated)
            if _panel_fit(image, details, dpi, square) != (part, True):
                return None
    except (ImportError, ValueError, OSError, subprocess.SubprocessError, cv.error,
            np.linalg.LinAlgError) as error:
        print(f'Separate maxi scan not confirmed: {error}', file=sys.stderr)
        return None

    return part, image, {'upright': upright, 'mixed_backing': mixed, **details}


def crop(source, part, dpi):
    if part not in ('front', 'insert'):
        return None
    result = scanned_panel(source, dpi)
    return result[1:] if result and result[0] == part else None
