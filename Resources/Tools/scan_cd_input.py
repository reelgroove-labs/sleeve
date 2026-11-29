#!/usr/bin/env python3
"""Cd-invoer leesbaar maken (alleen voor cd; vinyl gebruikt dit niet).

Sommige scans laden niet in Pillow, terwijl macOS ze wel opent: TIFF's van 1200 dpi met een XMP-blok als
tuple laten Pillow vastlopen in exif_transpose (TypeError, Trails of Fails cd, 29 nov 2026). Dan maakt
`sips` er een PNG-kopie van (zelfde pixels, maat en dpi). Laadt een scan gewoon, dan blijft alles zoals het is.
(Claude, 29 nov 2026; plan docs/superpowers/plans/2026-11-29-cd-indeling.md, taak 2.)
"""
import hashlib, os, subprocess
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def _load(path):
    with Image.open(path) as im:
        im.load()


def readable(path, work):
    """(path, None) als Pillow de scan laadt; anders (png-kopie, reden). ValueError met de bestandsnaam als
    ook sips hem niet kan omzetten."""
    try:
        _load(path)
        return path, None
    except Exception as e:                       # elke leesfout: de uitwijkroute proberen
        reason = f'{type(e).__name__}: {e}'
    return _convert(path, work, reason), reason


def png_copy(path, work):
    """Altijd een PNG-kopie (voor bestandssoorten die de app niet aanneemt, zoals psd)."""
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
