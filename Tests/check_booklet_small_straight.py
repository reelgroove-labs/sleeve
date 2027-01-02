"""A partly repaired straight edge must retain its renewed warning and all pixels."""
from pathlib import Path
import sys
import copy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
from scan_booklet_backing import preserved_straight_progress, straight_gain
from unittest.mock import patch
import scan_booklet_backing as backing
import scan_vinyl_booklet as booklet

ppm, width, gain = 24, 900, 3
original = np.random.default_rng(42).integers(0, 256, (200, width, 4), dtype=np.uint8)
original[:, :, 3] = 255
extra = original[:gain].copy()
fixed = np.concatenate((extra, original))
before = dict(status='conflict', findings=[dict(side='top', kind='missing_paper', span_px=[100, 700], depth_mm=.95)],
              unmeasured=[], source_samples={'top': 200})
after = copy.deepcopy(before)
after['findings'][0].update(span_px=[300, 716], depth_mm=.85)
after['source_samples']['top'] = 250
assert preserved_straight_progress(before, after, original, fixed, 'top', gain, ppm)
assert after['status'] == 'conflict' and after['findings']
for turn, side in enumerate(('top', 'right', 'bottom', 'left')):
    first, last = copy.deepcopy(before), copy.deepcopy(after)
    for r in (first, last):
        r['findings'][0]['side'] = side
        r['source_samples'] = {side: next(iter(r['source_samples'].values()))}
    a, b = np.rot90(original, -turn), np.rot90(fixed, -turn)
    assert preserved_straight_progress(first, last, a, b, side, gain, ppm)

for problem in ('pixels', 'wave', 'gap', 'backing', 'neighbour', 'unsupported', 'more loss', 'no support'):
    checked, image = copy.deepcopy(after), fixed.copy()
    if problem == 'pixels': image[gain+10, 100, 0] ^= 1
    if problem == 'wave': image[0, 400, 3] = 0
    if problem == 'gap': checked['unmeasured'] = [dict(side='left', span_px=[0, 20])]
    if problem == 'backing': checked['findings'][0]['kind'] = 'retained_backing'
    if problem == 'neighbour': checked['findings'].append(dict(side='left', kind='missing_paper', span_px=[0, 30], depth_mm=.2))
    if problem == 'unsupported': checked['source_samples']['top'] = 199
    if problem == 'more loss': checked['findings'][0].update(span_px=[0, 899], depth_mm=1.1)
    if problem == 'no support': checked.pop('source_samples')
    assert not preserved_straight_progress(before, checked, original, image, 'top', gain, ppm), problem

distance = np.full(width, 5.)
delta = np.full((125, width), 30.)
assert straight_gain([distance, distance], distance, delta, 90, ppm) == 0
assert straight_gain([distance, distance], distance, delta, 90, ppm, clearance_mm=.10) == 3
curved = np.full(width, 25.)
curved[width//2-24:width//2+24] = 5.
# Long margins do not permit extending through the shallow centre.
assert straight_gain([curved, curved], curved, delta, 90, ppm, clearance_mm=.10) == 3
assert not straight_gain([distance, distance+ppm], distance, delta, 90, ppm, clearance_mm=.10)
one = distance.copy(); one[:width//2] = np.nan
other = distance.copy(); other[width//2:] = np.nan
assert not straight_gain([one, other], distance, delta, 90, ppm, clearance_mm=.10)
bad = distance.copy(); bad[400] = np.nan
assert not straight_gain([distance, distance], bad, delta, 90, ppm, clearance_mm=.10)
delta[88, 400] = 0
assert not straight_gain([distance, distance], distance, delta, 90, ppm, clearance_mm=.10)
pending = dict(before, unmeasured=[dict(side='left', span_px=[20, 120])])
confirmed = dict(status='verified', findings=[], unmeasured=[])
progress = dict(after, repaired=[dict(side='top', added_px=3)])
with patch.object(backing.cv, 'imread', return_value=original), \
        patch.object(booklet, 'is_large_sheet', return_value=True), \
        patch.object(booklet, 'audit_booklet_recovery') as source, \
        patch.object(backing, 'review_backing') as repair, \
        patch('scan_paper_border_review.save') as save:
    stitch = dict(path='assembly', frame=np.eye(3).tolist())
    for proof in (None, (pending, {}, {}), (confirmed, {}, {})):
        source.return_value = proof
        assert backing.recover_small_straight_margin('page', ['a', 'b'], ppm, pending, {'a': []}, stitch) is pending
    source.return_value = (after, {}, {})
    repair.return_value = progress
    assert backing.recover_small_straight_margin('page', ['a', 'b'], ppm, pending, {'a': []}, stitch) is progress
    assert source.call_args.kwargs['registered_print']
    assert repair.call_args.kwargs['_small_progress']
    assert np.array_equal(source.call_args.args[0], original)
    save.assert_not_called()

with patch.object(booklet, '_verify_booklet_gaps', return_value=confirmed), \
        patch.object(booklet, 'finish_straight_margin', return_value=confirmed), \
        patch.object(backing, 'recover_small_straight_margin') as late:
    assert booklet.verify_booklet_gaps('page', ['a', 'b'], 600, before, source_frames={'a': np.eye(3)}, stitch=stitch) is confirmed
    late.assert_not_called()

shift = np.array([[1., 0., 3.], [0., 1., 2.], [0., 0., 1.]])
with patch.object(booklet, '_verify_booklet_gaps', return_value=pending), \
        patch.object(booklet, 'finish_booklet_review', return_value=pending), \
        patch.object(booklet, 'finish_straight_margin', return_value=pending), \
        patch('scan_leaf_transition.verify_short_spans', return_value=pending), \
        patch.object(backing, 'recover_small_straight_margin', return_value=progress) as late:
    pending['booklet_source_frames'] = {'a': shift.tolist(), 'b': shift.tolist()}
    frames = {'a': np.eye(3), 'b': np.eye(3)}
    assert booklet.verify_booklet_gaps('page', ['a', 'b'], 600, before, source_frames=frames, stitch=stitch) is progress
    assert np.allclose(late.call_args.args[-1]['frame'], shift)
    late.reset_mock()
    pending['booklet_source_frames']['b'] = np.eye(3).tolist()
    assert booklet.verify_booklet_gaps('page', ['a', 'b'], 600, before, source_frames=frames, stitch=stitch) is pending
    late.assert_not_called()
print('PASS: straight source-checked progress, original pixels and remaining DOUBT preserved')
