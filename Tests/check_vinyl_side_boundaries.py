"""A slow batch must not spend an earlier scan's OCR allowance while it waits for a retry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from functools import partial
import io
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
import scan_slots as slots
import scan_vinyl_ocr as ocr


A, B = 'sidea', 'sideb'


def check(stacks, expected, *, retry_method='level'):
    """Uppercase is read immediately, lowercase on retry.
    A dot means blank, '!' times out and '#' represents a failed OCR worker.
    """
    labels = {}
    groups = []
    for stack in stacks:
        paths = [f'Scan {i}.tif' for i in range(len(labels) + 1, len(labels) + len(stack) + 1)]
        labels.update(zip(paths, stack))
        groups.append(['side', paths, 'record rim'])
    slots.set_order(list(labels))
    readers = {}
    elapsed = 0.

    @ocr.for_scan
    def initial(path, work, single_letters=False):
        nonlocal elapsed
        reader = ocr.current()
        reader.remaining()  # Start the real per-scan allowance.
        readers[path] = reader, reader.end
        # A retry fits now, but waiting for even one more scan is too long.
        elapsed += ocr.TOTAL * (1.1 if labels[path] == '!' else .6)
        if labels[path] == '#':
            reader.failed = True
        if reader.unavailable():
            return None
        return {'A': A, 'B': B}.get(labels[path])

    @ocr.for_scan
    def retry(path, *, method):
        reader = ocr.current()
        assert (reader, reader.end) == readers[path], f'{path} received a new OCR allowance'
        if reader.unavailable() or method != retry_method:
            return None
        return {'a': A, 'b': B}.get(labels[path])

    # One available worker makes the queue deterministic without real delays.
    with patch('concurrent.futures.ThreadPoolExecutor', return_value=ThreadPoolExecutor(1)), \
         patch.object(ocr, 'time', SimpleNamespace(monotonic=lambda: elapsed)), \
         patch.object(ocr, '_sources', {}), patch.object(ocr, '_worker', None), \
         patch.object(slots, 'printed_record_side', initial), \
         patch.object(slots, 'read_measured_record_label', partial(retry, method='measured')), \
         patch.object(slots, 'read_level_record_label', partial(retry, method='level')), \
         redirect_stderr(io.StringIO()):
        result = slots.assign_printed_sides(groups, (A, B))

    # Check every original path, including order, duplicates and the actual cut.
    scans = list(labels)
    wanted = []
    offset = 0
    for side, count in expected:
        wanted.append((side, scans[offset:offset + count]))
        offset += count
    assert offset == len(scans)
    actual = sorted(((side, paths) for side, paths, _ in result), key=lambda item: slots.number_key(item[1][0]))
    assert actual == wanted, (stacks, actual, wanted)


# A close-up of the next side was attached to the preceding stack.
check(('A....b', '....'), [(A, 5), (B, 5)])
check(('A..b', '....B'), [(A, 3), (B, 6)], retry_method='measured')
check(('B....a', '..'), [(B, 5), (A, 3)], retry_method='measured')
check(('B..a', '...A'), [(B, 3), (A, 5)])

# The overlap cut can also come too early. If both markers occur in the
# second stack, its last marker belongs to that stack.
check(('..', 'AB.'), [(A, 3), (B, 2)])
check(('...', 'bA..'), [(B, 4), (A, 3)])

# Interrupted OCR cannot prove where the boundary lies. A clean blank
# reading still permits the usual proposal by scan order.
for interruption in ('!', '#'):
    check(('A....' + interruption, 'B.'), [(A, 5), ('unknown', 1), (B, 2)])
    check((interruption + '..', '..' + interruption), [('unknown', 3), ('unknown', 3)])
check(('...', '..'), [('side', 3), ('side', 2)])
check(('A.....', 'B.'), [(A, 6), (B, 2)])
check(('A..', 'a.'), [('unknown', 3), ('unknown', 2)])

# A partial import can still use a legible label, never an invented mate.
check(('b..!',), [(B, 4)], retry_method='measured')
check(('a.b',), [('unknown', 3)])
check(('!..',), [('side', 3)])


def place_closeup(score_a, score_b, *, interrupted=False):
    """The separate-label pass sees shared artwork on otherwise identified sides."""
    first, detail, last = scans = ['Scan 1.tif', 'Scan 2.tif', 'Scan 3.tif']
    groups = [[A, [first], 'printed A'], ['unknown', [detail], 'check side'], [B, [last], 'printed B']]
    slots.set_order(scans)
    scores = {first: score_a, last: score_b}

    def overlap(left, right):
        other = right if left == detail else left
        return scores[other], 25., 0.

    with patch.object(slots, 'label_side', return_value=None), patch.object(slots, 'link', overlap):
        options = {'unresolved': {detail}} if interrupted else {}
        placed = slots.place_label_scans(groups, {detail: (55., 55., 50.)},
                                         {path: path for path in scans}, (A, B), **options)
    assert sorted(path for _, paths, _ in placed for path in paths) == scans, placed
    by_path = {path: part for part, paths, _ in placed for path in paths}
    assert by_path[first] == A and by_path[last] == B, placed
    return by_path[detail]


assert place_closeup(60, 60) == 'unknown'
assert place_closeup(60, 240) == B
assert place_closeup(60, 240, interrupted=True) == 'unknown'
assert place_closeup(240, 60, interrupted=True) == 'unknown'

# A row profile can prioritize both horizontal directions without discarding
# any of the eight OCR rotations. Exercise both diagonals and slight skew.
label = np.full((256, 256), 240, np.uint8)
for y in range(84, 182, 18):
    cv2.putText(label, '01  SAMPLE TRACK', (55, y), cv2.FONT_HERSHEY_SIMPLEX, .5, 20, 1, cv2.LINE_AA)
for tilt, preferred in [(43, {-45, -225}), (-47, {-135, -315})]:
    rotation = cv2.getRotationMatrix2D((128, 128), tilt, 1.)
    diagonal = cv2.warpAffine(label, rotation, (256, 256), borderValue=240)
    angles = slots.label_reading_angles(diagonal)
    assert sorted(angles, reverse=True) == list(range(0, -360, -45)), angles
    assert set(angles[:2]) == preferred, (tilt, angles)

print('Vinyl side boundaries, per-scan OCR deadlines, separate labels, partial imports and OCR angles passed.')
