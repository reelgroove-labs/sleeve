"""CD input that Pillow cannot load gets a PNG copy (sips); only for that error."""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from PIL import Image
import scan_cd_input as I

work = tempfile.mkdtemp()

# test_fallback_only_on_error: a normal scan comes back unchanged, without a copy
ok = os.path.join(work, 'normal.png')
Image.new('RGB', (40, 30), (10, 20, 30)).save(ok, dpi=(600, 600))
assert I.readable(ok, work) == (ok, None)

# test_tiff_xmp_tuple: when loading fails (TypeError in exif_transpose) there is a PNG copy that does load, with the
# same size and dpi
real_load = I._load
I._load = lambda p: (_ for _ in ()).throw(TypeError('expected string or bytes-like object')) if p == ok else real_load(p)
copy, reason = I.readable(ok, work)
I._load = real_load
assert copy != ok and copy.endswith('.png') and 'TypeError' in reason, (copy, reason)
with Image.open(copy) as im:
    im.load(); assert im.size == (40, 30) and round(im.info['dpi'][0]) == 600

tof = Path(__file__).resolve().parents[3] / 'onderzoek/tof-cd-20261129/bron/front.tiff'
if tof.exists():                                      # the real scan (13 MB), only on the development Mac
    copy, reason = I.readable(str(tof), work)
    assert copy != str(tof) and reason, reason
    with Image.open(copy) as im:
        im.load(); assert round(im.info['dpi'][0]) == 1200

# test_unreadable_reports_name: not readable, not with sips either: error with the file name
bad = os.path.join(work, 'broken scan.tif')
Path(bad).write_bytes(b'no image')
try:
    I.readable(bad, work); raise AssertionError('no error')
except ValueError as e:
    assert 'broken scan.tif' in str(e), e

# test_bridge_reports_name: for CDs the bridge names the unreadable scan (not "No slots filled in")
import json, subprocess
req = os.path.join(work, 'req.json'); os.makedirs(os.path.join(work, 'uit'), exist_ok=True)
json.dump({'action': 'suggestGroups', 'inputs': [{'path': bad, 'reference': False}], 'format': 'cd', 'discogs': '',
           'slots': [], 'output': os.path.join(work, 'uit')}, open(req, 'w'))
out = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'Resources/studio_bridge.py'), req],
                     capture_output=True, text=True).stdout
ev = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
assert any(e.get('event') == 'error' and 'broken scan.tif' in e.get('message', '') for e in ev), ev[-3:]

print('Unreadable CD input: PNG copy only after a read error; otherwise an error with the file name.')
