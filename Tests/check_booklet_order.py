"""Vinyl pages keep their source pair, order and proof through resume and Rename Files."""
import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as bridge
import scan_name
import scan_slots as slots
from scan_checkpoint import FOLDER, ScanCheckpoint, recipe

cv2.setNumThreads(1)
cv2.setRNGSeed(1)

# Two unrelated 290 mm pages at the sorter's 2 px/mm scale. Only scanner
# metadata and thumbnail I/O are stubbed. SIFT and arrangement are real.
rng = np.random.default_rng(42)
tiles = {}
for page in ('1', '2'):
    sheet = np.full((594, 584, 3), 255, dtype=np.uint8)
    sheet[7:-7, 2:-2] = rng.integers(30, 241, (580, 580, 3), dtype=np.uint8)
    tiles['L'+page], tiles['R'+page] = sheet[:, :420], sheet[:, 164:]

for order in [('L1', 'R1', 'L2', 'R2'), ('L1', 'L2', 'R1', 'R2')]:
    names = {f'{i}.tif': key for i, key in enumerate(order)}
    slots.LINKS.clear()
    with patch.object(slots.scan_dpi, 'derived_by', return_value=None), \
         patch.object(slots.scan_dpi, 'size_px', return_value=(5000, 7000)), \
         patch.object(slots, 'scan_mm', return_value=(210, 297)), \
         patch.object(slots, 'small', side_effect=lambda path, work: tiles[names[path]]), \
         patch.object(slots, 'thumb', return_value=(None, 1)), \
         patch.object(sys, 'argv', ['slots', '', 'vinyl', '', *names]), \
         contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as output:
        slots.main()
    groups = json.loads(output.getvalue())['groups']
    assert [(g['part'], [names[p] for p in g['files']]) for g in groups] == [
        ('insert', ['L1', 'R1']), ('insert', ['L2', 'R2'])], groups

# An exact second copy of the right scan makes the association ambiguous.
feats = {name: slots.features(tiles[key]) for name, key in [('a', 'L1'), ('b', 'R1'), ('c', 'R1')]}
singles = [['a'], ['b'], ['c']]
groups, ambiguous = slots.pair_booklet_halves(singles, feats, {}, set(), {})
assert groups == singles and ambiguous == set('abc')
assert bridge.release_format({'format': 'auto'}, ['insert', 'insert']) == 'vinyl'
assert bridge.release_format({'format': 'cd'}, ['insert']) == 'cd'
assert bridge.release_format({'format': 'auto', 'packaging': 'maxi'}, ['insert']) == 'cd-maxi'
with patch.object(bridge, 'is_cd', return_value=True):
    assert bridge.release_format({'format': 'auto'}, ['insert']) != 'vinyl'


def source_check(result, **kw):
    assert Path(result['booklet_stitch_check']['path']).is_file()
    result['paper_border_audit'] = {'status': 'verified'}


def worker(req, part, files, output, work, decision, fmt, dpi, target, occurrence):
    assert fmt == 'vinyl'
    if dpi == 1200 and occurrence == 2:
        assert (output/FOLDER/'0'/'result.json').is_file(), 'first page has no safe checkpoint'
        assert not list(work.parent.glob('*/stitch.png')), 'previous stitch still occupies space'
    if req.get('resumeFrom'):
        assert occurrence == 1, 'checked second page should have been reused'
    work.mkdir(parents=True)
    stitch = work / 'stitch.png'
    stitch.write_bytes(b'stitch')
    path = output / ('album_insert.png' if occurrence == 1 else 'album_insert_2.png')
    path.write_bytes(Path(files[0]).read_bytes())
    return dict(part=part, scans=files, path=str(path), verdict='GOOD', dpi=dpi,
                booklet_stitch_work=str(work), booklet_stitch_check={'path': str(stitch)})


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    rows = []
    for page in ('1', '2'):
        for half in ('L', 'R'):
            scan = root / (page + half + '.tif')
            scan.write_bytes((page + half).encode())
            rows.append(dict(group=page, path=str(scan), part='insert'))
    layout = bridge.layout_from_groups(rows)
    saved = root / '.sleeve-references.json'
    saved.write_text(json.dumps({'reference_files': ['photo.jpg']}))
    bridge.remember_layout(rows, layout)
    first = json.loads(saved.read_text())
    bridge.remember_layout(rows[2:], layout[1:])
    assert json.loads(saved.read_text()) == first
    assert len(first['scan_groups']) == 2 and first['reference_files'] == ['photo.jpg']

    def run(dpi, **extra):
        events = []
        with patch.object(bridge, 'facts_part', worker), \
             patch.object(bridge, 'verify_paper_file', source_check), \
             patch.object(bridge, 'review_saved_vinyl'), \
             patch.object(bridge, 'release_resolution', return_value=(dpi, False)), \
             patch.object(bridge, 'emit', side_effect=lambda kind, **kw: events.append((kind, kw))), \
             patch.object(concurrent.futures, 'as_completed', side_effect=lambda jobs: reversed(list(jobs))):
            bridge.facts_scan(dict(format='auto', output=str(root), **extra), rows, layout, root/'work')
        dest = Path(next(k['path'] for kind, k in events if kind == 'destination'))
        report = json.loads((dest/'Studio-processing.json').read_text())
        assert [x['occurrence'] for x in report['outputs']] == [1, 2]
        published = {p['path']: p for kind, k in events if kind == 'outputs' for p in k['files']}
        assert [p['occurrence'] for p in published.values()] == [1, 2]
        assert [Path(path).read_bytes() for path in published] == [b'1L', b'2L']
        assert bridge.booklet_occurrence([str(dest/'album_insert_2.png')]) == 2
        return dest, list(published.values())

    run(1200)
    previous, _ = run(600)
    (previous/FOLDER/'0'/'result.json').unlink()
    _, outputs = run(600, resumeFrom=str(previous))
    events = []
    with patch.object(bridge, 'emit', side_effect=lambda kind, **kw: events.append((kind, kw))), \
         patch.object(scan_name, 'get'), patch.object(scan_name, 'release_name', return_value='new_insert'):
        # A partial selection must not renumber the remaining page.
        bridge.names_preview(dict(discogs='https://www.discogs.com/release/123'), outputs[1:])
        suggestions = next(k['rows'] for kind, k in events if kind == 'names')
        assert [p['newName'] for p in suggestions] == ['new_insert_2.png']
        bridge.names_apply(dict(output=str(root), proposals=suggestions), outputs[1:])
        copies = next(k['files'] for kind, k in events if kind == 'outputs')
        assert copies[0]['occurrence'] == 2 and Path(copies[0]['path']).read_bytes() == b'2L'

    # A renamed page may be the only known previous version. The model
    # carries its occurrence even outside the original processing folder.
    retry_rows = [dict(row, occurrence=copies[0]['occurrence']) for row in rows[2:]]
    with patch.object(bridge, 'facts_part', return_value=outputs[1]) as retry, \
         patch.object(bridge, 'verify_source_result'), patch.object(bridge, 'review_saved_vinyl'), \
         patch.object(bridge, 'release_resolution', return_value=(600, False)), patch.object(bridge, 'emit'):
        bridge.scan(dict(format='auto', output=str(root), rerunPart='insert',
                         earlier=[copies[0]['path']]), retry_rows, root/'work')
    assert retry.call_args.args[6] == 'vinyl' and retry.call_args.kwargs['occurrence'] == 2

    stub = root/'scan_facts_route.py'
    stub.write_text("import sys, json\nfrom pathlib import Path\n"
                    "(Path(sys.argv[sys.argv.index('--work')+1])/'ocr-booklet-incomplete').touch()\n"
                    "print(json.dumps(dict(part='insert', verdict='DOUBT', upright=dict(verdict='DOUBT'))))\n")
    with patch.object(bridge, 'tool', return_value=stub), patch.object(bridge, 'emit'), \
         patch('scan_dpi.derived_by', return_value=None):
        incomplete = bridge.facts_part(dict(format='vinyl'), 'insert', layout[0]['files'],
                                        root, root/'ocr-work', fmt='vinyl')
    assert incomplete.get('ocr_incomplete') == 'Booklet text reading was interrupted.'

    # A verified margin credit explains the recovery. Preserve the interrupted
    # read in the diagnostic record and never overrule a separate edge doubt.
    stub.write_text("import sys, json\nfrom pathlib import Path\n"
                    "(Path(sys.argv[sys.argv.index('--work')+1])/'ocr-failed').touch()\n"
                    "print(json.dumps(dict(part='insert', verdict='DOUBT', why=['edge uncertain'],"
                    "upright=dict(verdict='GOOD', read_upright=['verified booklet margin credit']))))\n")
    with patch.object(bridge, 'tool', return_value=stub), patch.object(bridge, 'emit') as emit, \
         patch('scan_dpi.derived_by', return_value=None):
        recovered = bridge.facts_part(dict(format='vinyl'), 'insert', layout[0]['files'],
                                      root, root/'margin-work', fmt='vinyl')
    assert recovered['ocr_incomplete'] and recovered['verdict']=='DOUBT'
    assert recovered['why']==['edge uncertain']
    assert any(call.args[0]=='log' and 'printed margin credit' in call.kwargs.get('message','')
               for call in emit.call_args_list)

    # Keep and an unresolved edge cannot bypass content checks. Neither
    # state is proof that the page passed its source comparison.
    jobs = [('insert', layout[0]['files'])]
    settings = recipe(dict(format='vinyl'), jobs)
    original = Path(jobs[0][1][0])
    for kind in ('keep', 'unmeasured'):
        old, good, changed = [root/(kind+tag) for tag in ('old', 'good', 'changed')]
        for folder in (old, good, changed):
            folder.mkdir()
        image = old/'page.png'
        image.write_bytes(b'old')
        page = dict(part='insert', scans=jobs[0][1], path=str(image), verdict='GOOD')
        if kind == 'keep':
            page['decision'] = {'crop': 'keep'}
        else:
            page.update(verdict='DOUBT', paper_border_audit={'status': 'unmeasured'})
        ScanCheckpoint(old, settings).save(0, page)
        resumed = ScanCheckpoint(good, settings)
        assert resumed.recover(old, jobs) and not resumed.verified_pages
        before = original.stat()
        original.write_bytes(b'XX')
        os.utime(original, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert not ScanCheckpoint(changed, settings).recover(old, jobs)
        original.write_bytes(b'1L')
        os.utime(original, ns=(before.st_atime_ns, before.st_mtime_ns))

print('Vinyl booklets: pairing, slot persistence, ordered export, renaming and safe early resume passed.')
