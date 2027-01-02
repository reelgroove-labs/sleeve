"""Vinyl inserts: one decision must drive pixels, orientation evidence and edge geometry."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as bridge
import scan_facts as facts
import scan_facts_route as route
import scan_leaf_orientation as leaf
import scan_upright as up
import scan_vinyl_booklet as booklet
import scan_vinyl_ocr as ocr

cv.setNumThreads(1)


def page_case(expected, *, count=2, choice=None, verdict='GOOD', text=180, credit=(False, None),
              code=0, portrait=None, border_warning=False):
    """Run the actual decision, PNG export and final audit using tiny simulated scan stages."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        scans = [str(folder / f'{i}.png') for i in range(count)]
        crop = np.zeros((96, 114, 3), np.uint8)
        crop[7, 11] = (23, 45, 80)
        for path in scans:
            Image.fromarray(crop).save(path, dpi=(300, 300))
        args = ['facts', '--part', 'insert', '--format', 'vinyl', '--out', str(folder/'out'),
                '--work', str(folder/'work'), *scans]
        if choice is not None:
            args += ['--decision', json.dumps(dict(rotate=choice))]

        def simulate(command, **kwargs):
            name = Path(command[1]).name
            if name == 'scan_stitch.py':
                assert cv.imwrite(command[2], crop)
            elif name == 'scan_facts.py':
                path = command[command.index('--out') + 1]
                assert cv.imwrite(path, crop)
                data = dict(dpi=300, verdict='GOOD', loose_sheet_mm=[9, 8],
                            why=['edge uncertain'] if border_warning else [],
                            raw_to_crop_px=np.eye(3)[:2].tolist())
                Path(path+'.facts.json').write_text(json.dumps(data))
            elif name == 'scan_upright.py':
                assert choice is None, 'Manual direction must not be reinterpreted by OCR'
                assert '--loose-vinyl-sheet' in command and '--out' not in command
                assert ('--booklet-overlap' in command) == (count > 1)
                data = dict(verdict=verdict, rotate_clockwise=text, read_upright=['test'])
                return subprocess.CompletedProcess(command, code, json.dumps(data), '')
            else:
                raise AssertionError(command)
            return subprocess.CompletedProcess(command, 0, '', '')

        buf = io.StringIO()
        with (patch.object(sys, 'argv', args), patch.object(route, 'already_cut', return_value=None),
              patch.object(route, 'stitch_cache_get', return_value=None), patch.object(route, 'stitch_cache_put'),
              patch.object(route, 'step'), patch.object(subprocess, 'run', side_effect=simulate),
              patch.object(leaf, 'early_booklet_credit', return_value=credit) as early,
              patch.object(leaf, 'booklet_direction', return_value=portrait) as fallback,
              patch.object(facts, 'trim_white_insert_sides', side_effect=lambda image, *rest: (image, (0, 0))),
              patch.object(facts, 'level_white_insert_sides', return_value=False),
              patch.object(facts, 'report_vinyl_edge_tone'),
              patch.object(booklet, 'recover_booklet_edge', side_effect=lambda image, *rest: (image, None)) as edge,
              contextlib.redirect_stdout(buf)):
            route.main()
        result = json.loads(buf.getvalue())
        assert early.called == (choice is None and count > 1)
        if choice is not None or credit[0]:
            fallback.assert_not_called()
        pixels = cv.imread(result['path'])
        angle = expected or 0
        assert np.array_equal(pixels, np.rot90(crop, -angle // 90)), result
        assert result['upright']['rotate_clockwise'] == angle, result
        if count > 1:
            matrix = edge.call_args.args[3]
            x, y, _ = np.rint(matrix @ [11, 7, 1]).astype(int)
            assert np.array_equal(pixels[y, x], crop[7, 11])
        result['paper_border_audit'] = {'status': 'verified'}
        with patch.object(bridge, 'emit'):
            bridge.review_saved_vinyl(result)
        assert result['upright']['verdict'] == ('DOUBT' if expected is None else 'GOOD'), result
        assert result['verdict'] == ('DOUBT' if expected is None or border_warning else 'GOOD'), result
        if border_warning:
            assert 'edge uncertain' in result['why']
        if expected is None:
            assert 'rotate90' in result['choices']


for count in (1, 2):
    for angle in (0, 90, 180, 270):
        page_case(angle, count=count, text=angle)
        page_case(angle, count=count, choice=angle)
page_case(90, choice=90, verdict='DOUBT')
page_case(90, choice=90, border_warning=True)
page_case(None, code=1)
page_case(None, text=25)
page_case(270, verdict='DOUBT', portrait=270)
page_case(90, verdict='DOUBT', credit=(True, 90))
page_case(90, verdict='READABLE', text=90, credit=(True, 90))
for verdict in ('GOOD', 'READABLE'):
    page_case(None, verdict=verdict, credit=(True, 90))
    page_case(None, verdict=verdict, credit=(True, None))

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    left, right = [folder / d / '01.tif' for d in ('left', 'right')]
    for file in (left, right):
        file.parent.mkdir()
        file.write_bytes(b'original')
    files = list(map(str, (left, right)))
    route.save_decision(left.parent, files, 'insert', {'rotate': 90})
    old = folder / 'output.png'
    Image.new('RGB', (12, 12)).save(old)
    before = old.read_bytes()
    with patch.object(cv, 'imwrite', return_value=False):
        try:
            route.save_insert(old, np.zeros((24, 24, 3), np.uint8), 300)
        except OSError:
            pass
        else:
            raise AssertionError('Failed PNG write reported as complete')
    assert old.read_bytes() == before and not list(folder.glob('.insert-*'))
    with patch.object(bridge, 'emit'):
        bridge.facts_decide(dict(part='insert', choice='keep', path=str(old), scans=files), folder)
    assert route.remembered(left.parent, files) == dict(rotate=90, crop='keep')
    left.write_bytes(b'different contents')
    assert not route.remembered(left.parent, files)

    # Work with just the proposed footer when recognition stalls or is unavailable.
    page = np.zeros((1650, 1650, 3), np.uint8)
    page[-24:] = 255
    page[-12:-2, 400:600] = 0
    reader = ocr.Reader(folder)
    with (patch.object(ocr, 'current', return_value=reader),
          patch.object(leaf, '_tesseract', return_value='mock'),
          patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('mock', 2))):
        assert leaf.early_booklet_credit(page) == (True, None)
        assert reader.flag('booklet-incomplete').exists() and not reader.unavailable()
    with (patch.object(leaf, '_tesseract', return_value=None), patch.object(os, 'access', return_value=False),
          patch.object(leaf, 'portrait', return_value=90) as face):
        assert leaf.booklet_direction(page) is None
        face.assert_not_called()

    # Low confidence is ignored only for the vinyl sheet route. Two scales must differ.
    payload = '90\t0.001\tPicture credits\n'
    with patch.object(up, 'run_ocr', return_value=payload):
        assert up.read_rotations(str(old))[90] == ['Picture credits']
        assert not up.read_rotations(str(old), min_confidence=up.BOOKLET_CONFIDENCE)[90]
    sizes = []

    def read_small(params, timeout):
        sizes.append(cv.imread(params[0]).shape[:2])
        return '90\t0.93\tPicture credits\n'

    with patch.object(up, 'run_ocr', side_effect=read_small):
        first = up.read_rotations(str(old), min_confidence=up.BOOKLET_CONFIDENCE)
        assert up.sparse_text_orientation(str(old), first, booklet_side=12)['rotate_clockwise'] == 90
        assert len(set(sizes)) == 2

# The bottom and right edges show the same corner. Distinguish it from two actual blocks.
page = np.zeros((2700, 2700, 3), np.uint8)
page[2350:2390, 2360:2440] = 255
lines = [f'common words here credits {n} paragraph' for n in ('first', 'second', 'third')]


def read_edge(path, **kwargs):
    return {0: [], 90: list(lines) if cv.imread(path).max() else [], 180: [], 270: []}


with patch.object(up, 'read_rotations', side_effect=read_edge), patch.object(up, 'ocr_unavailable', return_value=False):
    assert up.sheet_margin_text(page) is None
    page[200:240, 200:280] = 255
    result = up.sheet_margin_text(page)
    assert result['rotate_clockwise'] == 90
    assert result['readable_text_per_rotation'][90] == 2 * up.readable_text_score({90: lines})[0][90]
print('Booklet direction, saved pixels, source geometry, manual choices, OCR and independent margins OK.')


def native_words(extra, confidence=96):
    rows = ['Original recording credits for the printed booklet', extra]
    return [(line, word, confidence, 30, 12) for line, text in enumerate(rows) for word in text.split()]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    work = root/'reader'
    work.mkdir()
    (root/'vinyl-vision-accurate-timeout').touch()
    (work/'vinyl-vision-fast-timeout').touch()
    words = root/'words.json'
    words.write_text('[]')
    sample = root/'sheet.png'
    small = np.zeros((128, 128, 3), np.uint8)
    assert cv.imwrite(str(sample), small)
    reader = ocr.Reader(work)
    reader.remaining()
    original_end = reader.end
    a = native_words('Published and produced by musicians')
    b = native_words('Tracks recorded throughout the summer')
    replies = [[], a, [], [], [], b, [], []]
    with (patch.object(ocr, 'current', return_value=reader),
          patch.object(leaf, '_tesseract', return_value='mock'),
          patch.object(up, 'booklet_text_regions', return_value=[small[:64], small[64:]]),
          patch.object(leaf, '_read_words') as read):
        for invalid in (replies[:-1] + [None], replies[:4] * 2, replies[:4] + [[], [], [], b],
                        replies[:4] + [[], native_words('Second region', confidence=10), [], []]):
            read.side_effect = invalid
            assert up.native_booklet_text(small) is None
        read.reset_mock()
        read.side_effect = replies
        with patch('cd_ocr.recognize.recognize') as node:
            args = ['upright', str(sample), '--words', str(words), '--loose-vinyl-sheet']
            buf = io.StringIO()
            with patch.object(sys, 'argv', args + ['--booklet-overlap']), contextlib.redirect_stdout(buf):
                up.main()
            result = json.loads(buf.getvalue())
            assert result['rotate_clockwise'] == 90 and 'two booklet text regions' in result['read_upright']
            assert read.call_count == 8 and reader.before_local is None
            assert reader.end == original_end
            assert all(call.args[2] <= original_end - 12 for call in read.call_args_list)
            node.assert_not_called()
            # A responsive reader can still return no usable text. The same
            # one-shot fallback may resolve that case, never a conflicting vote.
            for verdict, evidence, count in [('DOUBT', [], 8), ('DOUBT', ['unresolved text'], 0),
                                             ('GOOD', [], 0)]:
                read.reset_mock()
                read.side_effect = replies
                response = dict(rotate_clockwise=0,verdict=verdict,read_upright=evidence)
                buf = io.StringIO()
                with (patch.object(sys, 'argv', args + ['--booklet-overlap']), contextlib.redirect_stdout(buf),
                      patch.object(up, 'sheet_reading', return_value=(response, 0))):
                    up.main()
                assert json.loads(buf.getvalue())['rotate_clockwise'] == (90 if count else 0)
                assert read.call_count == count and reader.before_local is None and reader.end == original_end
            # A single insert and a reader without the native executable
            # must still delegate to the regular local fallback.
            node.side_effect = lambda path, boxes, deadline: '' if boxes else (
                '90\t0.95\tOriginal production and recording for this printed booklet\n')
            for flags in ([], ['--booklet-overlap']):
                read.reset_mock()
                buf = io.StringIO()
                executable = None if flags else 'mock'
                with (patch.object(sys, 'argv', args + flags), contextlib.redirect_stdout(buf),
                      patch.object(leaf, '_tesseract', return_value=executable)):
                    up.main()
                assert json.loads(buf.getvalue())['rotate_clockwise'] == 90
                read.assert_not_called()
                assert reader.before_local is None
            assert all(call.kwargs['deadline'] == original_end for call in node.call_args_list)
        reader.end = 0
        read.reset_mock()
        assert up.native_booklet_text(small) is None
        read.assert_not_called()
print('Native booklet fallback: two independent four-way readings, unchanged deadline and Node fallback OK.')

# A small face can corroborate an independent, long enough title. Never use
# the face by itself or count a duplicated word as a second title word.
sheet = np.full((900, 900, 3), 202, np.uint8)
for y in range(75, 350, 25):
    cv.rectangle(sheet, (200, y), (218, y+14), (22, 22, 22), 2)
assert 90 in leaf._heading_axis(sheet[:, :, 0])
heading = [(1, 'Studio', 94, 135, 23), (1, 'Recordings', 95, 205, 23)]
with patch.object(leaf, '_read_words') as read, patch.object(leaf, '_subject_direction') as face:
    for angle in (0, 90, 180, 270):
        face.return_value = angle
        data = [[], [], [], []]
        data[angle//90] = heading
        read.side_effect = data
        assert leaf.sparse_booklet_text(np.rot90(sheet, (angle-90)//90), float('inf'))['rotate_clockwise'] == angle
    for replies, subject in (([[], heading, [], []], None), ([[], heading, [], []], 270),
                             ([[], heading, [], heading], 90), ([[], heading, [], None], 90),
                             ([[], heading[:1]*2, [], []], 90), ([[], [], [], []], 90)):
        read.side_effect = replies
        face.return_value = subject
        assert leaf.sparse_booklet_text(sheet, float('inf')) is None

# No second margin pass can invalidate a completed empty reading just because
# the whole-page search used the remaining OCR time.
with (patch.object(leaf, '_margin_votes', side_effect=AssertionError('repeated margin reading')),
      patch.object(leaf, '_edge_votes', return_value=set()), patch.object(leaf, 'portrait', return_value=90)):
    assert route.insert_orientation(sheet, dict(verdict='DOUBT'), (False, None), '', True)[0] == 90
    assert route.insert_orientation(sheet, dict(verdict='DOUBT'), (True, None), '', True)[0] is None
print('Independent title and subject agreement, contradictions, interrupted probes and empty margin reuse OK.')

# The bundled word reader runs Node. Ask for all four turns once per patch.
# Neither partial output, timeout, nor repeated lines count as corroboration.
import time
import cd_ocr.location as location

# Read all turns of a sparse heading in one packaged call. A matching
# portrait remains mandatory and the original deadline cannot be extended.
with (patch.object(location, 'PACKAGED', True),
      patch.object(leaf, '_local_word_pages', return_value=[[], heading, [], []]) as batch,
      patch.object(leaf, '_subject_direction', return_value=90) as face):
    stop = time.monotonic() + 4
    assert leaf.sparse_booklet_text(sheet, stop)['rotate_clockwise'] == 90
    batch.assert_called_once()
    turns, end = batch.call_args.args
    assert len(turns) == 4 and end <= stop and face.call_args.args[1] == stop
    assert all(np.array_equal(turn, np.rot90(sheet[:, :, 0], -n)) for n, turn in enumerate(turns))
    face.return_value = 270
    assert leaf.sparse_booklet_text(sheet, stop) is None
    batch.return_value = None
    face.return_value = 90
    assert leaf.sparse_booklet_text(sheet, stop) is None
from types import SimpleNamespace


def pages_for(angle, extra):
    rows = {}
    for row_id, text, confidence, w, h in native_words(extra):
        rows.setdefault(row_id, []).append(dict(text=text, confidence=confidence,
                                               bbox=dict(x0=0, y0=0, x1=w, y1=h)))
    content = [dict(words=row) for row in rows.values()]
    return [json.dumps(dict(lines=content if n == angle else [])).encode() for n in range(0, 360, 90)]


with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    with (patch.object(location, 'PACKAGED', True),
          patch.object(leaf, '_tesseract', return_value='bundled'),
          patch('os.access', return_value=True), patch.object(Path, 'is_file', return_value=True),
          patch.object(subprocess, 'run') as worker,
          patch.object(up, 'booklet_text_regions', return_value=[small[:64], small[64:]])):
        for angle in (0, 90, 180, 270):
            batch = pages_for(angle, 'Different session and recording musicians')
            other = pages_for(angle, 'Separate label and producer credits')
            for second, valid in ((other, True), (batch, False), (other[:-1], False),
                                  (other + [other[0]], False), ([b'{'] * 4, False),
                                  (pages_for((angle+180) % 360, 'Contradictory readable text'), False),
                                  (None, False)):
                reader = ocr.Reader(directory)
                reader.end = time.monotonic() + 16
                worker.reset_mock()
                worker.side_effect = [SimpleNamespace(returncode=0, stdout=b'\n'.join(group))
                                      if group is not None else subprocess.TimeoutExpired('node', 4)
                                      for group in (batch, second)]
                with patch.object(ocr, 'current', return_value=reader):
                    result = up.native_booklet_text(small)
                assert worker.call_count == 2
                assert all(len(call.args[0]) == 6 and 0 < call.kwargs['timeout'] <= 4
                           for call in worker.call_args_list)
                if valid:
                    assert result and result['rotate_clockwise'] == angle, result
                else:
                    assert result is None, result
        assert reader.flag('booklet-incomplete').exists()

# Several dense blocks in just one area still supply only one independent vote.
dense = np.full((2760, 2760, 3), 255, np.uint8)
for y in range(42, 900, 28):
    cv.putText(dense, 'The same line repeated in one region', (20, y),
               cv.FONT_HERSHEY_SIMPLEX, .65, (5, 5, 5), 2)
assert len(list(up.booklet_text_regions(dense, compact=True))) == 1
dense[-920:, -920:] = 255-dense[:920, :920]
for n in range(4):
    patches = list(up.booklet_text_regions(np.rot90(dense, n), compact=True))
    assert len(patches) == 2 and all(max(im.shape) < 500 and np.median(im) > 128 for im in patches)
print('Compact booklet regions and packaged OCR: one worker per patch, full turns and independent evidence OK.')

def block(degrees, extra):
    return {angle: ['Printed text in a booklet', extra] if angle == degrees else [] for angle in up.ROTATE}


good = [block(90, 'One recording studio in Europe'), block(90, 'Additional credited musicians')]
against = block(270, 'Conflicting direction on the same paper')
assert up._booklet_consensus(good)['rotate_clockwise'] == 90
for position in range(3):
    assert up._booklet_consensus(good[:position] + [against] + good[position:]) is None

