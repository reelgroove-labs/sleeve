"""Booklet-specific safeguards, independent of the large archive."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as bridge
import scan_upright as up
import scan_stitch
from scan_checkpoint import ScanCheckpoint, recipe, FOLDER
from scan_vinyl_booklet import booklet_source_frames


with tempfile.TemporaryDirectory() as tmp, patch.object(bridge, 'emit'):
    root = Path(tmp)
    scans = [root / directory / '01.tif' for directory in ('left', 'right')]
    for scan in scans:
        scan.parent.mkdir()
        Image.new('RGB', (16, 16)).save(scan)
    files = list(map(str, scans))
    eye = np.eye(3)
    shifted = eye.copy()
    shifted[0, 2] = 9
    meta = scan_stitch.scans_meta([1, 0], [(16, 16)]*2, eye, [eye, shifted], eye,
                                  SimpleNamespace(small=False, scans=files), 1, 600)
    sidecar = root / 'raw.scans.json'
    sidecar.write_text(json.dumps(meta))
    frames = booklet_source_frames(root/'raw', files, eye)
    assert [frames[p][0][2] for p in files] == [0, 9]
    del meta['scans'][0]['source_index']
    sidecar.write_text(json.dumps(meta))
    try:
        booklet_source_frames(root/'raw', files, eye)
    except ValueError as exc:
        assert 'Ambiguous' in str(exc)
    else:
        raise AssertionError('Ambiguous tile silently reused')

    words = root / 'words.json'
    words.write_text('["Artist"]')
    turns = {0: [], 90: ['Artist'], 180: [], 270: []}
    for text, expected in [([], 'DOUBT'), (['Reading the original credits',
                                             'Original production and recording'], 'READABLE')]:
        turns[0] = text
        capture = io.StringIO()
        with patch.object(sys, 'argv', ['upright', files[0], '--words', str(words), '--loose-vinyl-sheet']), \
             patch.object(up, 'ocr_lines', return_value=[dict(text='Artist', direction=90)]), \
             patch.object(up, 'read_rotations', return_value=turns), contextlib.redirect_stdout(capture):
            up.main()
        reading = json.loads(capture.getvalue())
        assert reading['verdict'] == expected, reading
        if text:
            assert reading['rotate_clockwise'] == 0

    old = root / 'old'
    old.mkdir()
    path = old / 'album_insert_3.png'
    Image.new('RGB', (32, 16)).save(path)
    page = dict(part='insert', path=str(path), scans=files, dpi=600, verdict='DOUBT',
                why=['Source border check: unknown.'], choices=['keep'])
    (old/'Studio-processing.json').write_text(json.dumps(dict(route='facts', format='vinyl', results=[page])))
    assert bridge.booklet_occurrence([str(path)]) == 3
    with patch('scan_paper_border_review.verify_and_repair', return_value=dict(status='verified')):
        uncertain = dict(page, why=page['why']+['orientation unclear'])
        bridge.verify_source_result(uncertain, 'vinyl')
        assert uncertain['why'] == ['orientation unclear'] and uncertain['verdict'] == 'DOUBT'
        bridge.verify_source_result(page, 'vinyl')
        assert page['verdict'] == 'GOOD' and not page['why'] and not page['choices']
    # A confirmed part of a margin is not an approval of the entire side.
    # This applies both on first inspection and after reusing an old page.
    for field in ('findings','unmeasured'):
        basis='measured booklet trim lies within half a millimetre of the paper edge'
        conflict=dict(status='conflict',confirmed_sections=[dict(side=s,basis=basis) for s in ('right','top')],
                      **{field:[dict(side='right',span_px=[3,15],kind='missing_paper')]})
        stored=dict(page,why=[],message='Photo credit retained. The right cut is within the measured paper margin.')
        with patch('scan_paper_border_review.verify_and_repair',return_value=conflict):
            bridge.verify_paper_file(stored,paper_format='vinyl',check_text=False,allow_repair=False)
        assert stored['verdict']=='DOUBT' and 'right' in stored['why'][0]
        assert stored['message']=='Photo credit retained. The top cut is within the measured paper margin.',stored
    jobs = [('insert', files)]
    settings = recipe(dict(format='vinyl'), jobs)
    ScanCheckpoint(old, settings).save(0, page)
    def resume(name):
        folder = root / name
        folder.mkdir()
        checkpoint = ScanCheckpoint(folder, settings)
        reused = checkpoint.recover(old, jobs)
        assert set(reused) == checkpoint.verified_pages
        return reused
    assert resume('ok')[0]['verdict'] == 'GOOD'
    for i, file in enumerate([scans[0], old/FOLDER/'0'/path.name]):
        stat = file.stat()
        data = file.read_bytes()
        file.write_bytes(data[:-1]+bytes([data[-1]^1]))
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert not resume('invalid'+str(i))
        file.write_bytes(data)
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert resume('restored')[0]['verdict'] == 'GOOD'
print('Booklet geometry, reading direction, numbering, warnings and resume checks passed.')

# A local reader timeout on a dense sheet must not create a new deadline.
from scan_vinyl_ocr import Reader
reader = Reader()
reader.failed = True
reader.remaining()
image = np.zeros((2600, 2600, 3), dtype=np.uint8)
sample = '90\t0.95\tOriginal credits for the booklet\n90\t0.91\tMore words about the record'
second = sample.replace('credits', 'lyrics')
with patch.object(up.vinyl_ocr, 'current', return_value=reader), \
     patch('cd_ocr.recognize.recognize', side_effect=[sample, second, '', '']) as read:
    assert up.booklet_timeout_text(image)['rotate_clockwise'] == 90
    assert read.call_count == 4
    assert all(call.kwargs['deadline'] == reader.end for call in read.call_args_list)
with patch.object(up.vinyl_ocr, 'current', return_value=reader), \
     patch('cd_ocr.recognize.recognize', side_effect=[sample, second, second.replace('90\t', '270\t')]):
    assert up.booklet_timeout_text(image) is None
with patch.object(up.vinyl_ocr, 'current', return_value=reader), \
     patch('cd_ocr.recognize.recognize', side_effect=[sample, second.replace('90\t', '270\t')]) as read:
    assert up.booklet_timeout_text(image) is None
    reader.end = 0
    assert up.booklet_timeout_text(image) is None and read.call_count == 2
print('Booklet timeout: two matching readings required, conflict and expired time rejected.')

# A timeout with no other orientation proof needs a new attempt on resume.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    old, new = root/'old', root/'new'
    old.mkdir()
    new.mkdir()
    scan = root/'a.tif'
    scan.write_bytes(b'input')
    image = old/'page.png'
    image.write_bytes(b'page')
    jobs = [('insert', [str(scan)])]
    settings = recipe(dict(format='vinyl'), jobs)
    result = dict(part='insert', path=str(image), scans=[str(scan)], verdict='DOUBT',
                  upright=dict(verdict='DOUBT'), ocr_incomplete='Time limit',
                  paper_border_audit=dict(status='verified'))
    ScanCheckpoint(old, settings).save(0, result)
    assert not ScanCheckpoint(new, settings).recover(old, jobs)
    assert not (new/'page.png').exists()
print('Booklet with unconfirmed orientation is retried after a timeout.')
