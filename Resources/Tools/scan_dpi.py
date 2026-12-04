"""Resolution of a scan, based on facts.

Facts:
- A jpeg can hold two resolutions: in the JFIF part and in the EXIF part. Scanners write the real one in EXIF; a
JFIF value without a unit is only a ratio, not a resolution.
- EXIF without a unit means per inch, according to the EXIF standard.
- A flatbed scanner is at most A3 (about 300 x 430 mm). A scan that would be larger at its stored resolution has a
wrong resolution in the file."""
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SCANNER_MAX_MM = 450.0


def read(path):
    """Resolution in dpi from the file, or 0.0 if it holds no (reliable) one."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            exif = im.getexif()
            x, unit = exif.get(282), exif.get(296)
            candidates = []
            if x:
                try:
                    v = float(x)
                    if unit in (None, 2):
                        candidates.append(v)
                    elif unit == 3:
                        candidates.append(v * 2.54)
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
            jd, ju = im.info.get('jfif_density'), im.info.get('jfif_unit')
            if jd and ju in (1, 2):
                candidates.append(float(jd[0]) * (2.54 if ju == 2 else 1.0))
            d = im.info.get('dpi')
            if d and not candidates:
                candidates.append(float(d[0]))
    except Exception:
        return 0.0
    for v in candidates:
        if 50 < v < 5000 and max(w, h) / v * 25.4 <= SCANNER_MAX_MM:
            # If a scan is exactly the glass plate (A4, about 216 x 297 mm) at half the stored resolution and not at
            # the stored one, the file holds a doubled resolution (Wen D'r Maar Aan 2023: 5096 x 7016 px 'at 1200
            # dpi', a quarter plate; the real scan is 600 dpi).
            if v >= 600 and is_glass(w, h, v / 2) and not is_glass(w, h, v):
                return v / 2
            return v
    return 0.0


# Sleeve 0.5.52, fact: a program that stitches or marks scans writes its name in the EXIF field Software (For Bitter
# Or Worse 2009, 2022_scans: 'Scan 8 Panorama.jpg' = PTGui Pro 12.15, with watermark 'www.ptgui.com'; 'Scan
# 10_stitch.jpg' = Microsoft ICE v2.0.3.0). Such a file is not a scan but already made from scans. A scanner writes
# its own program (Apple Image Capture, Epson Scan) or nothing.
DERIVED_WORDS = ('ptgui', 'microsoft ice', 'image composite editor', 'panorama', 'stitch', 'hugin', 'autopano',
                 'photomerge', 'watermark')


def derived_by(path):
    """The name of the stitching or marking program from EXIF Software, or None if the file is a normal scan."""
    try:
        with Image.open(path) as im:
            software = str(im.getexif().get(305) or '').strip()
    except Exception:
        return None
    return software if software and any(w in software.lower() for w in DERIVED_WORDS) else None


def is_glass(w, h, dpi):
    """Is a scan of w x h pixels at this resolution exactly the A4 glass plate (about 216 x 297 mm)?"""
    a, b = sorted((w / dpi * 25.4, h / dpi * 25.4))
    return abs(a - 215.8) <= 1.5 and abs(b - 297.0) <= 1.5


def size_px(path):
    with Image.open(path) as im:
        return im.size
