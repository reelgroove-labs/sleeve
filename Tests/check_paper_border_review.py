"""The serialized cover must agree with the source, also after a fallback crop."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2 as cv
import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_paper_border_review import isolated_card_extension, printed_card_room, verify_and_repair


edge = SimpleNamespace(depth=np.zeros(360), valid=np.arange(360) < 144)
short_loss = {'kind': 'missing_paper', 'span_px': [150, 177]}
assert isolated_card_extension(edge, [short_loss], 10)
assert not isolated_card_extension(edge, [dict(short_loss, span_px=[120, 177])], 10)
edge.depth[148:163] = 4
assert not isolated_card_extension(edge, [short_loss], 10)


with TemporaryDirectory() as work:
    cv.setNumThreads(1)
    folder = Path(work)
    source = folder / 'scan.tif'
    exported = folder / 'export.png'
    raw = np.full((800, 1110, 3), (150, 100, 177), np.uint8)
    paper = np.full((652, 955, 3), (211, 226, 238), np.uint8)
    rng = np.random.default_rng(16)
    for (x, y), radius, ink in zip(rng.integers((30, 30), (925, 622), (350, 2)),
                                   rng.integers(3, 17, 350), rng.integers(10, 160, (350, 3))):
        cv.circle(paper, (int(x), int(y)), int(radius), tuple(map(int, ink)), -1, cv.LINE_AA)
    raw[80:732, 75:1030] = paper
    Image.fromarray(raw).save(source)

    metadata = PngImagePlugin.PngInfo()
    metadata.add_itxt('ScanInformation', 'keep on repair')

    def export(top=84, right=1026, bottom=728):
        Image.fromarray(raw[top:bottom, 79:right]).save(exported, dpi=(300, 300), pnginfo=metadata)

    export()
    clean = exported.read_bytes()
    result = verify_and_repair(exported, [source], 300)
    assert result['status'] == 'verified' and exported.read_bytes() == clean, result

    export(top=74, bottom=721)
    initial = verify_and_repair(exported, [source], 300, allow_repair=False)
    assert initial['status'] == 'conflict', initial
    assert {(f['side'], f['kind']) for f in initial['findings']} == {
        ('top', 'retained_backing'), ('bottom', 'missing_paper')}, initial
    result = verify_and_repair(exported, [source], 300)
    assert result['status'] == 'verified' and result['repaired'], result
    with Image.open(exported) as image:
        rgba = np.asarray(image.convert('RGBA'))
        assert image.text['ScanInformation'] == 'keep on repair' and round(image.info['dpi'][0]) == 300
    assert (rgba[:, :, :3] == raw[335, 315]).all(axis=2).any()
    assert not np.any((rgba[:, :, :3] == raw[0, 0]).all(axis=2) & (rgba[:, :, 3] >= 128))

    export(right=750)
    incomplete=exported.read_bytes()
    result = verify_and_repair(exported, [source], 300)
    assert result['status'] != 'verified' and any(f['side'] == 'right' for f in result['unmeasured']), result
    assert exported.read_bytes() == incomplete
    split = verify_and_repair(exported, [source], 300, excluded=('right',), allow_repair=False)
    assert split['status'] == 'verified', split

    export(right=1016)
    with Image.open(exported) as image:
        before=np.asarray(image.convert('RGB'))
    fixed=verify_and_repair(exported, [source], 300, straight_card=True)
    assert fixed['card_edge_restored_mm']['side']=='right', fixed
    with Image.open(exported) as image:
        after=np.asarray(image.convert('RGB'))
    assert after.shape[1]>before.shape[1]+8 and np.array_equal(after[:,:before.shape[1]],before)
    strip=after[:,before.shape[1]:]
    assert np.allclose(np.median(strip,axis=(0,1)),paper[0,0],atol=2)
    assert not np.any((strip==raw[0,0]).all(axis=2))

    # A pale backing can cast a dark strip before the distinct, textured
    # paper starts. Recover to the print boundary, not the shadow boundary.
    ppm=20.
    pad=50
    width=2000
    raw=np.full((200,width+2*pad,3),(90,175,210),np.uint8)
    raw[26:39]=(25,35,60)
    ink=16*(2*(np.arange(raw.shape[1])%2)-1)
    raw[39:]=np.uint8(np.array([105,80,170])+ink[None,:,None])
    outside=np.full(width,24.)
    source=(raw,np.ones(raw.shape[:2],bool),pad)
    face=printed_card_room(source,0,np.zeros(width),outside,ppm)
    assert .35*ppm<np.median(face)<.75*ppm,float(np.median(face))

print('Checked an intact export, automatic backing removal and print recovery, and a measured panel split.')
