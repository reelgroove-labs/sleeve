"""Final-PNG edge decisions from paired, independently saved raw scans."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_cd_maxi_edge import confirm_inset_panel_fold, panel_fold
from scan_loose_maxi_geometry import (
    fit_pale_straight_edge, recovery_crosses_notch_backing, refit_recovered_notch, rounded_shoulder,
)
from scan_maxi_geometry import correct_panel_folds
from scan_maxi_final import audit_final_png, audit_saved_cut, print_crossings, probes, record_audit, trim_confirmed_shadows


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
    missing_alpha = audit_final_png(intact, [intact], 300, check_foldout=True)
    lost_mask = dict(verdict='GOOD', choices=[], why=[])
    record_audit(lost_mask, missing_alpha, keep=False)
    assert lost_mask['verdict'] == 'DOUBT' and not missing_alpha['foldout_measured']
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

    # Compare the actual saved alpha with a measured notched source. A valid
    # rotation is allowed, but a later crop, bite or backing must be detected.
    path = output(folder, paper, 12, 0)
    with Image.open(path) as im:
        expected = np.asarray(im).copy()
    measured = cv.cvtColor(expected, cv.COLOR_RGBA2BGRA)
    with patch('scan_loose_maxi.scanned_panel', return_value=('front', measured, {})):
        audit = audit_final_png(path, [notched], 300, separate_part='front')
        assert audit['status'] == 'verified' and all(audit['source_samples'].values()), audit
        Image.fromarray(np.rot90(expected)).save(path)
        assert audit_final_png(path, [notched], 300, separate_part='front')['status'] == 'verified'
        bite = expected.copy()
        bite[:10, 440:475, 3] = 0
        backing = np.pad(expected, ((0, 0), (0, 8), (0, 0)), constant_values=255)
        for damaged, side, kind in ((expected[:, :-40], 'right', 'missing_paper'),
                                     (bite, 'top', 'missing_paper'),
                                     (backing, 'right', 'retained_backing')):
            Image.fromarray(damaged).save(path)
            audit = audit_final_png(path, [notched], 300, separate_part='front')
            assert audit['status'] == 'contradicted', audit
            assert any(n['side'] == side and n['kind'] == kind for n in audit['outline_differences']), audit
            verdict = dict(verdict='GOOD', choices=[], why=[])
            record_audit(verdict, audit, keep=False)
            assert verdict['verdict'] == 'DOUBT' and verdict['why']
    Image.fromarray(expected[:, :, :3]).save(path)
    unchecked = audit_final_png(path, [notched], 300, separate_part='front')
    verdict = dict(verdict='GOOD', choices=[], why=[])
    record_audit(verdict, unchecked, keep=False)
    assert verdict['verdict'] == 'DOUBT' and unchecked['status'] == 'unmeasured'

    # Matte purple backing, a cast shadow that extends into the candidate,
    # then a continuous bright face. Exercise all four orientations.
    pp = np.full((540, 800, 3), (159, 147, 186), np.uint8)
    for y, shade in enumerate(np.linspace((159, 147, 186), (60, 60, 60), 10), start=48):
        pp[y, 70:730] = shade
    pp[58:69, 70:730] = 60
    pp[69:480, 70:730] = 224
    pp[92:476, 76:724] = paper[23:407, 6:654]
    scan = folder / 'shadow.tif'
    Image.fromarray(pp).save(scan)
    cropped = cv.cvtColor(pp[64:475, 76:724], cv.COLOR_RGB2BGR)
    for k, side in enumerate(('top', 'left', 'bottom', 'right')):
        viewed = np.rot90(cropped, k)
        trimmed, notes = trim_confirmed_shadows(viewed, scan, 300)
        assert len(notes) == 1 and notes[0]['side'] == side, (k, notes)
        assert np.array_equal(trimmed, np.rot90(cropped[notes[0]['trim_px']:], k))
    clean = cropped[11:]
    assert trim_confirmed_shadows(clean, scan, 300)[0] is clean
    alpha = np.full(cropped.shape[:2], 255, np.uint8)
    alpha[:8, :40] = 0
    notched_crop = np.dstack((cropped, alpha))
    assert trim_confirmed_shadows(notched_crop, scan, 300)[0] is notched_crop
    # The same dark output border can be a stripe printed on the paper:
    # without a brighter exterior beyond the stripe it stays in place.
    pp[:58] = 224
    Image.fromarray(pp).save(scan)
    assert trim_confirmed_shadows(cropped, scan, 300)[0] is cropped
    pp[:69] = 60
    Image.fromarray(pp).save(scan)
    assert trim_confirmed_shadows(cropped, scan, 300)[0] is cropped

print('Final maxi PNG: artificial and genuine steps, ambiguous, missing and sub-tolerance source evidence.')

# Recovering a straight run can pull its sloped shoulder onto the backing.
# The check must distinguish that from a crop wholly on the printed surface.
ppm = 600 / 25.4
pad, width = 105, 680
columns = np.arange(-pad, width+pad)
notch = dict(start=dict(shoulder=[52., 152., 80.], tip=None))
true_edge = 62 + 52*np.clip((232-columns)/80, 0, 1)
inside = np.arange(245)[:, None]-true_edge
raw = np.full((245, len(columns), 3), (179, 154, 168), dtype=np.uint8)
raw[(inside >= -4) & (inside < 0)] = (114, 94, 105)
raw[inside >= 0] = (215, 229, 232)
covered = np.ones(raw.shape[:2], dtype=np.uint8)
initial = true_edge-pad+3
exposed = true_edge-pad-7
clean = true_edge-pad+1
assert recovery_crosses_notch_backing(raw, covered, 0, initial, exposed, notch, pad, ppm)
assert not recovery_crosses_notch_backing(raw, covered, 0, initial, clean, notch, pad, ppm)
covered[inside < 4] = 0
assert not recovery_crosses_notch_backing(raw, covered, 0, initial, exposed, notch, pad, ppm)

# A measured, longer shoulder can be recovered between exactly the same
# straight runs. Mirroring the panel must give the same mask in reverse.
rough_shoulder = [52., 152., 80.]
rough = 52*np.clip((232-columns)/80, 0, 1)
actual = rounded_shoulder(columns, (52., 163., 93., .14, .14, 0.))
samples = np.arange(0, len(columns), 5)
known = np.ones(len(samples), dtype=bool)
for step in (1, -1):
    coord, outline, measured = columns[::step], rough[::step], actual[::step]
    guess = outline[samples]
    fixed = refit_recovered_notch(coord[samples], coord, outline, guess,
                                 measured[samples]-guess, known, rough_shoulder, ppm)
    assert fixed is not None
    away = (coord < 123) | (coord > 290)
    assert np.array_equal(fixed[away], outline[away])
    assert np.quantile(abs(fixed[~away]-measured[~away]), .8) < .11*ppm

# A faint, distributed paper transition is stronger evidence than a dark
# block near the putative edge. The fit also needs actual scanner pixels.
pad, side, ppm = 52, 1400, 300 / 25.4
paper = np.full((2*pad, side+2*pad, 3), 255, dtype=np.uint8)
paper[pad+2:] = [254, 253, 252]
covered = np.ones(paper.shape[:2], dtype=np.uint8)
evidence = fit_pale_straight_edge(np.rot90(paper, -1), np.rot90(covered, -1), 1, side, pad, ppm)
assert np.max(np.abs(evidence[2]-2)) <= 2
block = np.full_like(paper, 255)
block[pad+2:, pad+side//3:pad+2*side//3] = 90
covered[pad-8:pad+2] = 0
for source, valid in ((block, np.ones_like(covered)), (paper, covered)):
    try:
        fit_pale_straight_edge(np.rot90(source, -1), np.rot90(valid, -1), 1, side, pad, ppm)
    except ValueError:
        pass
    else:
        raise AssertionError('The faint cut requires a distributed source transition and intact backing.')


# A crease, a printed rule, a free edge, and conflicting measurements.
ppm = 24
height,width = 1600, 217
origin = width//2
rows,x = np.ogrid[:height,:width]
line = origin+11 + .007*(rows-(height-1)/2)
distance = x-line
base = np.where(distance < 0, 165.+30*np.sin(rows/120),
                183.+42*np.cos(rows/200))
crease = -32*np.exp(-(distance/3.2)**2) + 22*np.exp(-((distance-6)/2.4)**2)
def rgb(luma):
    return np.repeat(np.uint8(np.clip(luma,0,255))[:,:,None],3,axis=2)
proof = panel_fold(rgb(base+crease), origin, ppm)
assert proof is not None, proof
expected = line[[0,-1],0]-origin
assert np.max(np.abs(proof-expected)) < .20*ppm, (proof,expected)
assert panel_fold(rgb(base-32*np.exp(-(distance/2.5)**2)),origin,ppm) is None
assert panel_fold(rgb(np.where(distance<0,191,base)+crease),origin,ppm) is None
image=np.full((height,2400,4),255,dtype=np.uint8)
unchanged,notes=correct_panel_folds(image,[('source','right',-proof)],ppm,'right')
assert unchanged is image and notes[0]['status']=='measured'
corrected,notes=correct_panel_folds(image,[('source','right',proof)],ppm,'right')
assert corrected.shape[1]<image.shape[1] and notes[0]['status']=='trimmed'
assert np.all(corrected[:,5:-12,:]==255)
ambiguous,notes=correct_panel_folds(image,[('a','right',proof),('b','right',proof+6)],ppm,'right')
assert ambiguous is image and notes[0]['status']=='conflict'

# A subtle crease between regions with different print texture can confirm
# an existing inset. The same method must not authorize moving the crop.
rows, cols = np.ogrid[:1450, :217]
distance = cols - (origin - 12 + .001*(rows-725))
outside = 188 + 28*np.sin(rows/64) + 32*np.sin(rows*1.65)
inside = 222 + 22*np.cos(rows/93) + 6*np.sin(rows*1.65)
shadow = 25*np.exp(-(distance/2.5)**2)
subtle = np.where(distance < 0, outside, inside) - shadow
aligned = confirm_inset_panel_fold(rgb(subtle), origin, ppm)
assert aligned is not None and np.max(np.abs(aligned-[-12.725, -11.276])) < .2*ppm
assert confirm_inset_panel_fold(rgb(subtle), origin-20, ppm) is None
assert confirm_inset_panel_fold(rgb(outside + np.zeros_like(cols) - shadow), origin, ppm) is None
assert confirm_inset_panel_fold(rgb(np.where(distance < 0, 211, inside) - shadow), origin, ppm) is None


# Continuous print beyond a proposed side must be retained. Uniform backing
# beyond the same side does not warrant keeping the entire scanner image.
with tempfile.TemporaryDirectory() as work:
    folder = Path(work)
    rng = np.random.default_rng(128)
    marks = rng.integers(30, 215, (550, 900, 3), dtype=np.uint8)
    raw = cv.GaussianBlur(marks, (3, 3), .7)
    rows = np.arange(len(raw))
    texture = (128 + 19*np.sin(rows*.83) + 5*np.cos(rows*.22)).astype(np.uint8)
    raw[:, 635:750] = texture[:, None, None]
    candidate = raw[:, :680].copy()
    path = folder / 'continuous-print.png'
    cv.imwrite(str(path), raw)
    assert print_crossings(candidate, path, 300) == ['right']
    raw[:, 680:] = 243
    path = folder / 'scanner-backing.png'
    cv.imwrite(str(path), raw)
    assert print_crossings(candidate, path, 300) == []


def check_curved_loss(folder, dpi, *, wide=False):
    """Same saved silhouette, two raw edges: straight paper and a real recess."""
    rng = np.random.default_rng(42)
    paper = cv.GaussianBlur(rng.integers(32, 217, (660, 940, 3), dtype=np.uint8), (3, 3), .7)
    backing = (185, 140, 212) if dpi == 300 else (239, 221, 158)
    w, h = (64, 26) if dpi == 600 else (32, 13)
    if wide:
        w, h = 140, 65
    x = 340
    inward = np.rint(h * np.sin(np.linspace(0, np.pi, w))).astype(int)
    # A monotone flap transition with antialiasing and minor edge noise
    # must not itself open a new review.
    ledge = h * np.clip((np.arange(paper.shape[1]) - x) / w, 0, 1)
    ledge[x-32:x-18] = 1
    ramp = np.uint8(255 * np.clip(np.arange(paper.shape[0])[:, None] + 1 - ledge, 0, 1))
    assert not any(p['jump'] for p in probes(ramp, dpi / 25.4))
    alpha = np.full(paper.shape[:2], 255, np.uint8)
    alpha[:h, x:x+w] = np.where(np.arange(h)[:, None] < inward, 0, 255)
    flat = folder / 'straight.tif'
    notch = folder / 'curved.tif'
    saved = folder / 'export.png'
    noise = 10 if dpi == 600 else 0
    shape = (paper.shape[0] + 180, paper.shape[1] + 180, 3)
    raw = (backing + rng.integers(-noise, noise + 1, shape)).astype(np.uint8)
    raw[90:-90, 90:-90] = paper
    Image.fromarray(raw).save(flat, dpi=(dpi, dpi))
    raw[90:-90, 90:-90][alpha == 0] = backing
    Image.fromarray(raw).save(notch, dpi=(dpi, dpi))
    rgba = np.dstack((paper, alpha))
    rgba[alpha == 0, :3] = 255
    for turn, side in enumerate(('top', 'left', 'bottom', 'right')):
        Image.fromarray(np.rot90(rgba, turn)).save(saved, dpi=(dpi, dpi))
        before = saved.read_bytes()
        audit = audit_final_png(saved, [flat], dpi)
        assert audit['status'] == 'contradicted', (dpi, side, audit)
        assert audit['candidate_steps'] == 0 and audit['candidate_recesses'] == 1, audit
        assert any(hit['side'] == side for hit in audit['missing_paper']), audit
        record = dict(verdict='GOOD', choices=[], why=[])
        record_audit(record, audit, keep=False)
        assert record['verdict'] == 'DOUBT' and side in ' '.join(record['why'])
        if not turn:
            assert audit_saved_cut(saved, [flat], dpi)['status'] != 'verified'
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
            import studio_bridge as bridge
            with patch.object(bridge,'verify_paper_file'):
                for source_path, expected in ((flat,'DOUBT'),(notch,'GOOD')):
                    for previous in ({}, dict(separate_panel=True, status='verified')):
                        row=dict(part='front',path=str(saved),dpi=dpi,scans=[str(source_path)],
                                 maxi_final_edge_audit=previous,verdict='GOOD',why=[],choices=[])
                        bridge.verify_source_result(row,'cd-maxi')
                        assert row['verdict']==expected,row
                        assert saved.read_bytes()==before
            supported = audit_final_png(saved, [notch], dpi)
            assert supported['status'] == 'within_tolerance' and supported['confirmed_recesses'] == 1, supported
            intact = dict(verdict='GOOD', choices=[], why=[])
            record_audit(intact, supported, keep=False)
            assert intact['verdict'] == 'GOOD' and not intact['why']
            assert audit_saved_cut(saved, [notch], dpi)['status'] == 'verified'
            assert audit_final_png(saved, [flat, notch], dpi)['status'] == 'unconfirmed'
            assert audit_final_png(saved, [folder / 'missing.tif'], dpi)['status'] == 'unmeasured'
        assert saved.read_bytes() == before


with tempfile.TemporaryDirectory() as work:
    for dpi in (300, 600):
        check_curved_loss(Path(work), dpi)
    check_curved_loss(Path(work), 600, wide=True)
print('Saved maxi: local curved losses checked against straight and genuinely notched TIFFs.')
