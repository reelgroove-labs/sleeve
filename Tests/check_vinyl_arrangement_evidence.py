"""Vinyl slot evidence must survive missed previews, repeated artwork and unreadable labels."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
import scan_slots as slots


def sides(labels, expected=('sidea', 'sideb')):
    groups = []
    markers = {}
    for i, stack in enumerate(labels):
        paths = [f'{i}-{j}.tif' for j, _ in enumerate(stack)]
        groups.append(['side', paths, 'rim'])
        markers.update(zip(paths, stack))
    slots.set_order(list(markers))
    with patch.object(slots, 'printed_record_side', side_effect=lambda path, *_a, **_kw: markers[path]), \
            patch.object(slots, 'read_measured_record_label', return_value=None), \
            patch.object(slots, 'read_level_record_label', return_value=None):
        assigned = slots.assign_printed_sides(groups, expected)
    assert sorted(p for group in assigned for p in group[1]) == sorted(markers)
    return {path: slot for slot, paths, _ in assigned for path in paths}


# No fallback to alphabetical order when the one known label says otherwise.
assert sides([['sideb'], [None]]) == {'0-0.tif': 'sideb', '1-0.tif': 'sidea'}
assert sides([[None], ['sidea']]) == {'0-0.tif': 'sideb', '1-0.tif': 'sidea'}
assert sides([['sideb'], [None]], ()) == {'0-0.tif': 'sideb', '1-0.tif': 'unknown'}
for letter in ('sidea', 'sideb'):
    assert set(sides([[letter], [letter]]).values()) == {'unknown'}
    assert set(sides([[letter, None], [None, letter]]).values()) == {'unknown'}
# Preserve a separate B scan captured at the transition between A and B.
assert sides([['sidea', 'sideb'], [None]]) == {'0-0.tif':'sidea', '0-1.tif':'sideb', '1-0.tif':'sideb'}


def jackets(*, code_on=(), download_failure=None, primary=0, missing_preview=None, reverse=False,
            one_group=False, detail=(), timeout=None, sticker=None, window=True):
    """Simulate the I/O and measured overlap groups, exercise the full assignment decision."""
    groups = [['1.tif', '2.tif'], ['3.tif', '4.tif']]
    if one_group:
        groups.pop()
    if reverse:
        groups.reverse()
    if detail:
        groups.append(list(detail))
    files = sum(groups, [])
    code = '1234567890128'
    release = dict(identifiers=[dict(type='Barcode', value=code)],
                   images=[dict(type='primary' if i == primary else 'secondary', uri=str(i)) for i in range(2)])
    image = np.zeros((310, 310, 3), np.uint8)
    data = cv2.imencode('.png', image)[1].tobytes()

    def get(url):
        if '/releases/' in url:
            return json.dumps(release)
        if int(url) == download_failure:
            raise OSError('download failed')
        return data

    def preview(path, work):
        if path == missing_preview or path in detail:
            return None, 0
        return image, 1.

    def matches(scan, images):
        # A match to the selected source index only. The other photo has different artwork.
        if scan is not image:
            return []
        return [(100, 0, np.eye(2, 3))]

    def probe(args, **kw):
        assert '--small-probe' in args, args
        path = args[2]
        if path == timeout:
            raise subprocess.TimeoutExpired(args, kw['timeout'])
        result = dict(verdict='FAILED')
        if path == sticker:
            result = dict(verdict='GOOD', shape='rect', area_frac=.04, size_mm=[40, 60], dpi=600, corner_px=60)
        return subprocess.CompletedProcess(args, 0, json.dumps(result), '')

    with contextlib.ExitStack() as context:
        context.enter_context(patch('scan_window_detail.has_window', return_value=window))
        context.enter_context(patch.object(slots.subprocess, 'run', side_effect=probe))
        context.enter_context(patch.object(slots, 'link', return_value=(slots.MIN_LINK+1, 0, 0)))
        context.enter_context(patch.object(sys, 'argv', ['slots', '/release/1234', 'vinyl', 'front,back', *files]))
        context.enter_context(patch.object(slots.scan_dpi, 'derived_by', return_value=None))
        context.enter_context(patch.object(slots.scan_dpi, 'read', return_value=25.4))
        context.enter_context(patch.object(slots.D, 'get', side_effect=get))
        context.enter_context(patch.object(slots.D, 'matches', side_effect=matches))
        context.enter_context(patch.object(slots, 'thumb', side_effect=preview))
        context.enter_context(patch.object(slots, 'barcodes', side_effect=lambda p: [code] if p in code_on else []))
        for name, result in dict(small=image, features=object(), record_rim=0, scan_mm=(210, 297),
                                 stacks=groups, related_paper_groups=groups, pair_booklet_halves=(groups, set()),
                                 extent_mm=(320,320)).items():
            context.enter_context(patch.object(slots, name, return_value=result))
        context.enter_context(contextlib.redirect_stderr(io.StringIO()))
        output = context.enter_context(contextlib.redirect_stdout(io.StringIO()))
        slots.main()
    assigned = json.loads(output.getvalue())['groups']
    assert sorted(f for g in assigned for f in g['files']) == sorted(files)
    if detail:
        return {f:g['part'] for g in assigned for f in g['files'] if f in detail}
    return [g['part'] for g in assigned]


# The back repeats the front picture at full size. No disc scans were supplied.
assert slots.stacks([], {}, {}) == []
assert jackets(code_on=['3.tif']) == ['front', 'back']
assert jackets(code_on=['3.tif'], reverse=True) == ['back', 'front']
assert jackets(code_on=['3.tif'], missing_preview='3.tif') == ['front', 'back']
assert jackets(code_on=['3.tif', '4.tif']) == ['front', 'back']
assert jackets(code_on=['1.tif'], one_group=True) == ['unknown']
assert jackets(code_on=['1.tif', '3.tif']) == ['unknown', 'unknown']
assert jackets(one_group=True, download_failure=0) == ['unknown']
assert jackets(one_group=True, primary=None, download_failure=0) == ['unknown']
assert jackets(one_group=True, primary=1, download_failure=1) == ['unknown']
assert jackets(one_group=True, primary=1, download_failure=0) == ['front']
assert jackets(one_group=True, primary=None) == ['front']
# A jacket-only set can join the window detail and the sticker on adjacent scans.
# Both outlines can look like windows. Require a positive sticker detection to split the pair.
for pair in (['5.tif', '6.tif'], ['6.tif', '5.tif']):
    args = dict(code_on=['3.tif'], detail=pair)
    assert jackets(**args, sticker='6.tif') == {'5.tif': 'front', '6.tif': 'sticker'}
    assert set(jackets(**args).values()) == {'insert'}
    assert set(jackets(**args, sticker='6.tif', window=False).values()) == {'insert'}
    for timeout in pair:
        assert set(jackets(**args, sticker='6.tif', timeout=timeout).values()) == {'unknown'}
assert jackets(code_on=['3.tif'], detail=['5.tif']) == {'5.tif': 'front'}
assert jackets(code_on=['3.tif'], detail=['5.tif'], timeout='5.tif') == {'5.tif': 'unknown'}
print('Vinyl arrangement: side markers, barcodes, unavailable photos, window details and sticker probes passed.')


# A partial import must not lose readable evidence just because the other
# side is absent. Conflicting readings cannot establish one side.
def single_stack(markers):
    items = [['side', sorted(markers), 'record rim']]
    with patch.object(slots, 'printed_record_side', return_value=None), \
            patch.object(slots, 'read_measured_record_label', side_effect=markers.get), \
            patch.object(slots, 'read_level_record_label', return_value=None):
        grouped = slots.assign_printed_sides(items, ('sidea', 'sideb'))
    assert len(grouped) == 1 and set(grouped[0][1]) == set(markers)
    return grouped[0][0]


assert single_stack({'1.tif': None, '2.tif':'sideb'}) == 'sideb'
assert single_stack({'1.tif':'sidea', '2.tif':None}) == 'sidea'
assert single_stack({'1.tif':'sidea', '2.tif':'sideb'}) == 'unknown'
assert single_stack({'1.tif':'sidec', '2.tif':None}) == 'unknown'
assert single_stack({'1.tif':None, '2.tif':None}) == 'side'  # unresolved until slot-count check
print('Partial vinyl scans: the second label reading also runs on a lone unreadable side.')
