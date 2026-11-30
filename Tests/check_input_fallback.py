"""Cd-invoer die Pillow niet kan laden krijgt een PNG-kopie (sips); alleen bij die fout. (plan 2026-11-29, taak 2)"""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from PIL import Image
import scan_cd_input as I

work = tempfile.mkdtemp()

# test_fallback_only_on_error: een gewone scan komt ongewijzigd terug, zonder kopie
ok = os.path.join(work, 'gewoon.png')
Image.new('RGB', (40, 30), (10, 20, 30)).save(ok, dpi=(600, 600))
assert I.readable(ok, work) == (ok, None)

# test_tiff_xmp_tuple: faalt het laden (zoals de Trails of Fails-TIFF: TypeError in exif_transpose), dan een
# PNG-kopie die wél laadt, met dezelfde maat en dpi
real_load = I._load
I._load = lambda p: (_ for _ in ()).throw(TypeError('expected string or bytes-like object')) if p == ok else real_load(p)
copy, reason = I.readable(ok, work)
I._load = real_load
assert copy != ok and copy.endswith('.png') and 'TypeError' in reason, (copy, reason)
with Image.open(copy) as im:
    im.load(); assert im.size == (40, 30) and round(im.info['dpi'][0]) == 600

tof = Path(__file__).resolve().parents[3] / 'onderzoek/tof-cd-20261129/bron/front.tiff'
if tof.exists():                                      # de echte scan (13 MB), alleen op de Mac mini
    copy, reason = I.readable(str(tof), work)
    assert copy != str(tof) and reason, reason
    with Image.open(copy) as im:
        im.load(); assert round(im.info['dpi'][0]) == 1200

# test_unreadable_reports_name: niet te lezen, ook niet met sips: fout met de bestandsnaam
bad = os.path.join(work, 'kapot scan.tif')
Path(bad).write_bytes(b'geen beeld')
try:
    I.readable(bad, work); raise AssertionError('geen fout')
except ValueError as e:
    assert 'kapot scan.tif' in str(e), e

# test_bridge_reports_name: de brug meldt bij cd de onleesbare scan met naam (niet "No slots filled in")
import json, subprocess
req = os.path.join(work, 'req.json'); os.makedirs(os.path.join(work, 'uit'), exist_ok=True)
json.dump({'action': 'suggestGroups', 'inputs': [{'path': bad, 'reference': False}], 'format': 'cd', 'discogs': '',
           'slots': [], 'output': os.path.join(work, 'uit')}, open(req, 'w'))
out = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'Resources/studio_bridge.py'), req],
                     capture_output=True, text=True).stdout
ev = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
assert any(e.get('event') == 'error' and 'kapot scan.tif' in e.get('message', '') for e in ev), ev[-3:]

print('Onleesbare cd-invoer: PNG-kopie alleen bij een leesfout; anders een fout met de bestandsnaam.')
