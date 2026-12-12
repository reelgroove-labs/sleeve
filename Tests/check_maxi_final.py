"""Final-PNG edge decisions from paired, independently saved raw scans."""
from pathlib import Path
import sys
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_maxi_final import audit_final_png, record_audit


def source(folder, name, paper, step, inset=0):
    image = np.full((540, 800, 3), 247, np.uint8)
    image[60:480, 70:730] = paper
    image[60:60+step, 70:400+inset] = 247
    path = folder / name
    Image.fromarray(image).save(path)
    return path


def output(folder, paper, step, quarter=0):
    # .5 mm inside a 300 dpi original. Keep precisely the same artwork for
    # every alpha variant and rotate the serialized PNG as the app would.
    rgb = paper[6:-6, 6:-6]
    alpha = np.full(rgb.shape[:2], 255, np.uint8)
    alpha[:step, :alpha.shape[1]//2] = 0
    rgba = np.dstack((rgb, alpha))
    path = folder / 'final.png'
    Image.fromarray(np.rot90(rgba, quarter)).save(path)
    return path


with tempfile.TemporaryDirectory() as work:
    folder = Path(work)
    rng = np.random.default_rng(128)
    marks = rng.integers(30, 218, (420, 660, 3), dtype=np.uint8)
    paper = cv.GaussianBlur(marks, (3, 3), .7)
    intact = source(folder, 'flat.tif', paper, 0)
    notched = source(folder, 'notch.tif', paper, 12)
    path = output(folder, paper, 12, 1)
    finding = audit_final_png(path, [intact], 300)
    assert finding['status'] == 'contradicted', finding
    defect, = finding['findings']
    assert defect['side'] == 'left' and abs(defect['cut_jump_px']) == 12, defect
    automatic = dict(verdict='GOOD', choices=[], why=[])
    record_audit(automatic, finding, keep=False)
    assert automatic['verdict'] == 'DOUBT' and automatic['choices'] == ['keep']
    assert '12 px' in automatic['why'][0]
    accepted = dict(verdict='GOOD', choices=[], why=[])
    record_audit(accepted, finding, keep=True)
    assert accepted['verdict'] == 'GOOD' and not accepted['why']
    assert audit_final_png(path, [notched], 300)['status'] != 'contradicted'
    shifted = source(folder, 'inset-notch.tif', paper, 12, inset=6)
    assert audit_final_png(path, [shifted], 300)['status'] != 'contradicted'
    assert audit_final_png(path, [notched, intact], 300)['status'] != 'contradicted'
    assert audit_final_png(path, [folder / 'missing.tif'], 300)['status'] == 'unmeasured'
    minor = audit_final_png(output(folder, paper, 2), [intact], 300)
    assert minor['status'] == 'within_tolerance', minor
    smooth = audit_final_png(output(folder, paper, 0), [intact], 300)
    assert smooth['status'] == 'no_step' and all(smooth['source_samples'].values()), smooth
    existing = dict(verdict='DOUBT', choices=['rotate0'], why=['which way is up'])
    record_audit(existing, smooth, keep=False)
    assert existing['verdict'] == 'DOUBT' and existing['choices'] == ['rotate0']
    record_audit(existing, finding, keep=False)
    assert existing['choices'] == ['rotate0'] and len(existing['why']) == 2

print('Final maxi PNG: artificial and genuine steps, ambiguous, missing and sub-tolerance source evidence.')
