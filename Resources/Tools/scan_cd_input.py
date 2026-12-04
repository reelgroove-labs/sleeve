#!/usr/bin/env python3
"""Makes CD input readable (CD only; vinyl does not use this).

Some scans do not load in Pillow while macOS does open them: 1200 dpi TIFFs with an XMP block as a tuple make
Pillow crash in exif_transpose (TypeError, Trails of Fails cd, 29 Nov 2026). `sips` then makes a PNG copy (same
pixels, size and dpi). If a scan loads normally, everything stays as it is. (Claude, 29 Nov 2026)"""
import hashlib, os, subprocess
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def _load(path):
    with Image.open(path) as im:
        im.load()


def readable(path, work):
    """(path, None) if Pillow loads the scan; otherwise (png copy, reason). ValueError with the file name if sips
    cannot convert it either."""
    try:
        _load(path)
        return path, None
    except Exception as e:                       # any read error: try the fallback route
        reason = f'{type(e).__name__}: {e}'
    return _convert(path, work, reason), reason


def png_copy(path, work):
    """Always a PNG copy (for file types the app does not accept, such as psd)."""
    return _convert(path, work, 'file type')


def _convert(path, work, reason):
    st = os.stat(path)
    key = hashlib.sha1(f'{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()[:16]
    copy = os.path.join(work, f'{os.path.splitext(os.path.basename(path))[0]}-{key}.png')
    if not os.path.exists(copy):
        r = subprocess.run(['/usr/bin/sips', '-s', 'format', 'png', path, '--out', copy], capture_output=True, text=True)
        if r.returncode or not os.path.exists(copy):
            raise ValueError(f'{os.path.basename(path)}: cannot be read ({reason})')
    try:
        _load(copy)
    except Exception as e:
        raise ValueError(f'{os.path.basename(path)}: cannot be read ({reason}; copy: {type(e).__name__})')
    return copy
