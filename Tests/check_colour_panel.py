"""Colour step: backlit photo, narrow transition along the label, Brightness and Vividness."""
import os, sys, tempfile, numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
import scan_colour as C

# 1. backlit: label in the photo much darker than in the scan -> no amplification, own exposure
gain, note = C.label_gain(np.array([.9, .9, .88], np.float32), np.array([.02, .015, .01], np.float32))
assert np.allclose(gain, 1) and 'backlit' in note['label_exposure'], note
# normal photo: label a little darker -> do match it
gain, note = C.label_gain(np.array([.9, .9, .88], np.float32), C.linear(np.array([.8, .8, .78], np.float32)))
assert 1 < gain.max() < C.BACKLIT_GAIN and 'label_exposure' not in note, (gain, note)

# 1b. a 'recognised' label that collapses to one point is not recognised (4 Dec 2026)
samples = os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Samples')
raw = Image.open(os.path.join(samples, 'Sample_sidea.png')).convert('RGBA'); orange = os.path.join(samples, 'Orange-reference.png')
with Image.open(orange) as photo: assert C.photo_target(raw, photo) is None, 'a falsely recognised label gives the colour'
assert C.shared_target([os.path.join(samples, 'Sample_sidea.png')], orange) is None
# 1c. one colour for all sides: the side that was recognised best counts
real = C.photo_target
C.photo_target = lambda raw, reference: (np.array([50., 1, 2]), {'matches': 30 if raw.getpixel((5, 5))[0] else 60})
t = tempfile.mkdtemp(); names = []
for i, red in enumerate((200, 0)):
    names.append(os.path.join(t, f'{i}.png')); Image.new('RGBA', (20, 20), (red, 0, 0, 255)).save(names[-1])
assert C.shared_target(names, orange)[1]['matches'] == 60 and C.shared_target(names[::-1], orange)[1]['matches'] == 60
C.photo_target = real

# 2. cut-out record: white label with black edge, purple vinyl, transparent hole and outside
n = 800; yy, xx = np.mgrid[:n, :n]; r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
img = np.zeros((n, n, 4), np.uint8)
img[r < .98] = (150, 70, 140, 255)                       # vinyl
img[r < .345] = (20, 20, 20, 255)                        # black label edge
img[r < .30] = (235, 232, 225, 255)                      # paper
img[r < .03] = 0                                         # centre hole
d = tempfile.mkdtemp(); src = os.path.join(d, 'record.png'); Image.fromarray(img).save(src, dpi=(600, 600))
ref = os.path.join(d, 'photo.png'); Image.new('RGB', (400, 400), (230, 60, 140)).save(ref)
C.photo_target = lambda raw, reference: None             # no label match in a plain photo: ring around the centre
outs = {}
for name, kw in (('normal', {}), ('lighter', {'lightness': 8}), ('brighter', {'vividness': 1.2})):
    dst = os.path.join(d, name + '.png'); C.recolor(src, ref, dst, **kw)
    outs[name] = np.asarray(Image.open(dst).convert('RGBA')).astype(int)
o = outs['normal']
assert (o[r < .34] == img[r < .34]).all(), 'label or hole changed'
assert (o[:, :, 3] == img[:, :, 3]).all(), 'transparency changed'
# just outside the label (1% of the radius) the vinyl already has the full new colour: no band
near = (r > .347) & (r < .352); far = (r > .6) & (r < .7)
assert np.abs(o[near][:, :3].mean(0) - o[far][:, :3].mean(0)).max() < 6, (o[near][:, :3].mean(0), o[far][:, :3].mean(0))
import cv2
lab = lambda a: cv2.cvtColor(a[far][:, :3].astype(np.float32)[None] / 255, cv2.COLOR_RGB2LAB)[0].mean(0)
assert lab(outs['lighter'])[0] > lab(o)[0] + 5, 'brightness does not work'
assert np.hypot(*lab(outs['brighter'])[1:]) > np.hypot(*lab(o)[1:]) * 1.1, 'saturation does not work'
print('colour panel: backlight, transition, brightness and saturation right')

# Turning in Final Check acts on the existing color copy, including all RGBA samples and its profile.
from pathlib import Path
from unittest.mock import patch
from PIL import ImageCms, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as B

with tempfile.TemporaryDirectory() as test_folder:
    folder = Path(test_folder)
    previous = folder / 'insert_color.png'
    pixels = np.arange(60 * 40 * 4, dtype=np.uint8).reshape((60, 40, 4))
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text('test_geometry', 'keep')
    Image.fromarray(pixels).save(previous, dpi=(300, 600), icc_profile=profile, pnginfo=metadata)
    before = previous.read_bytes()
    req = {'part': 'insert', 'path': str(previous), 'scans': [str(folder / 'raw.tif')], 'colourCopy': True,
           'why': ['which way is up: no text could be read clearly', 'other doubt'], 'choices': ['keep', 'rotate90']}
    for quarter in (0, 1, 2, 3):
        events = []
        req['choice'] = f'rotate{quarter * 90}'
        with patch.object(B, 'facts_part', side_effect=AssertionError('The raw scan must not be reprocessed')), \
             patch.object(B, 'emit', side_effect=lambda event, **values: events.append((event, values))):
            B.facts_decide(req, folder)
        file = next(values['files'][0] for event, values in events if event == 'outputs')
        assert file['previousVersion'] == str(previous) and file['path'] != str(previous)
        assert file['verdict'] == 'DOUBT' and file['why'] == ['other doubt'] and file['choices'] == ['keep']
        with Image.open(file['path']) as image:
            assert np.array_equal(np.asarray(image), np.rot90(pixels, -quarter))
            assert image.info['icc_profile'] == profile and image.text['test_geometry'] == 'keep'
            assert tuple(round(value) for value in image.info['dpi']) == ((600, 300) if quarter % 2 else (300, 600))
        audit = next(values['audits'][0] for event, values in events if event == 'audit')
        assert audit['readable'] and audit['colourApplied']
    assert previous.read_bytes() == before
print('Color copy rotated pixel-exactly, previous file and unrelated doubts kept.')
