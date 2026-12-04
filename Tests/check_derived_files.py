"""A stitched or watermarked file is not a scan (0.5.52). Panorama files made by PTGui and Microsoft ICE ended up in
the stack of side A. The EXIF field Software names the program; a scanner names its own program or nothing, and an
edit in Photoshop is not a stitched file."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
from PIL import Image
import scan_dpi
d = tempfile.mkdtemp()
def make(name, software):
    p = os.path.join(d, name); im = Image.new('RGB', (64, 64), (200, 120, 40)); ex = Image.Exif()
    if software:
        ex[305] = software
    im.save(p, exif=ex, dpi=(300, 300)); return p
derived = {'PTGui Pro 12.15 (www.ptgui.com)', 'Microsoft ICE v2.0.3.0', 'Panorama Stitcher Mini 1.11.2', 'iWatermark Pro'}
plain = {'Apple Image Capture', 'Adobe Photoshop 21.2 (Macintosh)', 'EPSON Scan', None}
for i, sw in enumerate(sorted(derived)):
    assert scan_dpi.derived_by(make(f'd{i}.jpg', sw)) == sw, sw
for i, sw in enumerate(sorted(plain, key=str)):
    assert scan_dpi.derived_by(make(f'p{i}.jpg', sw)) is None, sw
print('stitched or marked files (PTGui, Microsoft ICE, Panorama Stitcher, iWatermark) recognised; scans and Photoshop not')
