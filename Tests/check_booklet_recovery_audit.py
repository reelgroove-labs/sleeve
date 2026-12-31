"""Booklet repairs must match what a fresh reading of the visible edge reports."""
from pathlib import Path
import sys
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
import scan_booklet_backing as backing
import scan_vinyl_booklet as booklet
from scan_booklet_shadow import overlap_inside_depth, replace_shadowed_booklet_strip
from scan_paper_border_review import assessment

cv.setNumThreads(1)


def check_overlap(dpi):
    ppm = dpi / 25.4
    outside, inside = round(3.7 * ppm), overlap_inside_depth(ppm)
    shift = max(1, round(.18 * ppm))
    width = round(31 * ppm)
    paper = np.random.default_rng(42).integers(50, 240, (outside + inside, width, 3), dtype=np.uint8)
    shade = paper.copy()
    shade[outside:outside + round(.45 * ppm)] -= 50
    light = np.roll(paper, shift, axis=0)
    review = dict(unmeasured=[dict(side='top')], findings=[])
    tiles = booklet.booklet_overlap_tiles(shade[outside:], [], review, {'tile': np.eye(3)}, ppm)
    assert tiles[-2:] == (outside, inside)
    stations = np.arange(3, width - 3, max(1, round(.16 * ppm)))
    edge = np.full(len(stations), -.60 * ppm)
    yes = np.ones(len(stations), bool)
    visible = np.ones(paper.shape[:2], bool)
    shaded = shade, visible, edge, ~yes, yes

    def restore(donor, coverage):
        clear = donor, coverage, edge + shift, yes, ~yes
        return replace_shadowed_booklet_strip(shade[outside:], shaded, clear, outside, stations, ppm)

    restored = restore(light, visible)
    assert restored is not None
    assert np.array_equal(restored[0, width // 2], paper[outside, width // 2])
    assert np.array_equal(restored[round(ppm):], shade[outside + round(ppm):outside + len(restored)])
    # A caller with only the former 2.55 mm band must get a safe rejection.
    if inside > round(2.55 * ppm):
        end = outside + round(2.55 * ppm)
        assert restore(light[:end], visible[:end]) is None
    uncovered = visible.copy()
    uncovered[outside + shift + len(restored) - 1, width // 2] = False
    mask_checked = restore(light, uncovered)
    assert mask_checked is None or np.array_equal(mask_checked[:, width // 2],
                                                  shade[outside:outside + len(restored), width // 2])


def check_straight(turn, side):
    oriented = np.full((28, 200, 4), 255, np.uint8)
    oriented[0, :, 3] = 0
    oriented[1:3, :80, 3] = 0
    oriented[3, :80, 3] = 175
    image = np.ascontiguousarray(np.rot90(oriented, -turn))
    frames = {'tile': np.eye(3).tolist()}
    neighbour = booklet.SIDES[(turn + 1) % 4]
    original = dict(status='verified', unmeasured=[], findings=[],
                    confirmed_sections=[dict(side=side, span_px=[90, 130], depth_mm=.14),
                                        dict(side=side, span_px=[135, 160], depth_mm=[-.18, -.07]),
                                        dict(side=neighbour, span_px=[3, 27])],
                    repaired=[dict(side=side, pixels=6, kind='original booklet edge recovered')])
    renewed = [dict(side=side, span_px=[135, 160], depth_mm=[-.305, -.195]),
               dict(side=neighbour, span_px=[0, 23])]
    measured = dict(status='verified', findings=[], unmeasured=[], confirmed_sections=renewed)
    with patch.object(cv, 'imread', return_value=image), patch.object(booklet, 'save') as save, \
            patch.object(booklet, 'audit_booklet_recovery', return_value=None) as audit:
        # Without source evidence an old depth can be neither shifted nor reused.
        assert booklet.finish_straight_margin('page', original, 24, frames) is original
        assert booklet.finish_straight_margin('page', original, 24, frames, scans=['a', 'b']) is original
        audit.return_value = (dict(status='conflict'), {}, {})
        assert booklet.finish_straight_margin('page', original, 24, frames, scans=['a', 'b']) is original
        save.assert_not_called()
        audit.return_value = (measured, {}, {})
        result = booklet.finish_straight_margin('page', original, 24, frames, scans=['a', 'b'])
        save.assert_called_once()
        fixed = save.call_args.args[1]
        assert np.array_equal(np.rot90(fixed, turn), oriented[4:])
        assert np.array_equal(audit.call_args.args[0], fixed)
        assert result['confirmed_sections'] == renewed
        assert result['side_lengths'][neighbour] == 24
        assert result['repaired'][0]['pixels'] == 2
        shifted = np.array(result['booklet_source_frames']['tile'])
        assert tuple(shifted[:2, 2]) == (-4 if side == 'left' else 0, -4 if side == 'top' else 0)
        assert audit.call_args.args[2] == result['booklet_source_frames']
        # An unmeasured stretch after the trim requires a fresh trace on the
        # actual candidate. A single view or a conflict must never be enough.
        gap=dict(measured,status='unmeasured',unmeasured=[dict(side=side,span_px=[22,69])])
        audit.return_value=(gap,{}, {})
        save.reset_mock()
        with patch.object(backing,'review_backing',return_value=gap) as proof:
            assert booklet.finish_straight_margin('page',original,24,frames,scans=['a','b']) is original
            assert np.array_equal(proof.call_args.kwargs['candidate'],fixed)
            save.assert_not_called()
            proof.return_value=measured
            result=booklet.finish_straight_margin('page',original,24,frames,scans=['a','b'])
            assert result['straight_margin']['inset_px']==4
            save.assert_called_once()
            proof.reset_mock()
            audit.return_value=(dict(gap,findings=[dict(side=side,kind='missing_paper')]),{}, {})
            assert booklet.finish_straight_margin('page',original,24,frames,scans=['a','b']) is original
            proof.assert_not_called()


def check_newly_measured_loss():
    # Full registration can expose a shorter stretch of missing paper inside
    # a gap. It is still a conflict, even though more actual print was saved.
    loss = dict(kind='missing_paper', side='top', span_px=[100, 430], depth_mm=1.1)
    before = dict(status='conflict', findings=[loss], side_lengths={'top': 900},
                  unmeasured=[dict(side='top', span_px=[450, 700])], source_samples={'top': 200})
    newly_seen = dict(loss, span_px=[505, 550], depth_mm=.95)
    after = dict(before, findings=[newly_seen], unmeasured=[], source_samples={'top': 400})
    assert backing.improved_cut(before, after, 'top', 24)
    assert after['status'] == 'conflict' and after['findings'] == [newly_seen]
    assert not backing.improved_cut(before, dict(after, source_samples={'top': 200}), 'top', 24)
    for rejected in (dict(newly_seen, span_px=[770, 850]), dict(newly_seen, kind='retained_backing'),
                     dict(newly_seen, span_px=[450, 700], depth_mm=1.6)):
        assert not backing.improved_cut(before, dict(after, findings=[rejected]), 'top', 24)


def check_backing():
    # Three overlapping tiles show an inclined printed top and a short right crop.
    # Keep this fixture small. Only the physical page-size gate and file I/O are mocked.
    ppm, border, size = 360 / 25.4, 60, 850
    length = size + 2 * border
    raw = np.full((length, length, 3), (205, 160, 185), np.uint8)
    texture = np.random.default_rng(42).integers(30, 150, (length, length), np.uint8)
    distance = np.rint(np.linspace(7, 20, length)).astype(int)
    printed = np.arange(length)[:, None] >= border - distance
    printed[:, :border - 5] = False
    printed[:, border + size + 16:] = False
    printed[border + size + 5:] = False
    raw[printed] = texture[printed, None]
    initial = raw[border:-border, border:-border].copy()
    first = np.array([[1., 0., -border], [0., 1., -border], [0., 0., 1.]])
    second = first.copy()
    second[0, 2] += size // 3
    frames = {'a': first.tolist(), 'b': second.tolist(), 'c': first.tolist()}
    scans = list(frames)
    stitch = dict(path='stitch', frame=first.tolist())
    images = {'page': initial, 'stitch': cv.cvtColor(raw, cv.COLOR_BGR2BGRA),
              'a': raw[:, :2 * size // 3], 'b': raw[:, size // 3:], 'c': raw[:-175]}
    with patch.object(cv, 'imread', side_effect=lambda name, *args: images[name]), \
            patch('scan_paper_border_review.save') as save, patch.object(booklet, 'is_large_sheet', return_value=True):
        source = cv.cvtColor(initial, cv.COLOR_BGR2BGRA)
        review = assessment(booklet.inspect_booklet_edges(source, scans, frames, ppm), ppm)
        assert {f['side'] for f in review['findings']} == {'top', 'right'}

        def recover():
            return backing.review_backing('page', scans, ppm, review, frames, stitch)

        with patch.object(booklet, 'audit_booklet_recovery', return_value=None):
            assert recover() is review
            save.assert_not_called()
        with patch.object(backing, 'remaining_raster', return_value=None):
            partial = recover()
            assert partial['status'] == 'conflict'
            assert any(f['side'] == 'top' and f['depth_mm'] > .82 for f in partial['findings'])
            assert partial['side_lengths']['right'] > size
            fixed = save.call_args.args[1]
            audit = booklet.audit_booklet_recovery(fixed, scans, partial['booklet_source_frames'],
                                                   'top', ppm, None, registered_print=True)
            assert audit[0]['findings'] == partial['findings']
            # Apparent print on a lower sheet must not override a measured top leaf.
            columns = audit[2]['top'][0]
            evidence = {'top': (columns, np.zeros(len(columns)))}
            assembled = images['stitch'], first
            assert backing.remaining_raster(fixed, scans, frames, assembled, 'top', ppm, audit, evidence) is None
        save.reset_mock()
        result = recover()
        save.assert_called_once()
        image = save.call_args.args[1]
        top, right = np.array(image.shape[:2]) - size
        assert right > 0 and top > partial['side_lengths']['right'] - size
        assert np.array_equal(image[top:, :size, :3], initial)
        selected = np.s_[border - top:border + size, border:border + size + right]
        visible = image[:, :, 3] > 0
        assert printed[selected][visible].all()
        assert np.array_equal(image[:, :, :3][visible], raw[selected][visible])
        checked = booklet.audit_booklet_recovery(image, scans, result['booklet_source_frames'],
                                                 'top', ppm, None, registered_print=True)[0]
        assert result['status'] == checked['status'] == 'verified'
        for key in ('findings', 'unmeasured', 'side_lengths', 'source_samples', 'confirmed_sections'):
            assert result[key] == checked[key]


for resolution in (300, 600, 1200):
    check_overlap(resolution)
for index, direction in enumerate(booklet.SIDES):
    check_straight(index, direction)
check_newly_measured_loss()
check_backing()
print('PASS: overlap bounds, four straight cuts and source audits after adjacent booklet repairs')
