"""A failed part is retried and completed output is recovered before final adjustments."""
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as bridge
from scan_checkpoint import FOLDER, ScanCheckpoint, recipe

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    rows = []
    for part in ('front', 'back'):
        scan = root / part / 'Scan 001.tif'
        scan.parent.mkdir()
        scan.write_bytes(b'source')
        rows.append({'path': str(scan), 'group': part, 'part': part})
    jobs = [(row['group'], [row['path']]) for row in rows]
    request = {'format': 'cd', 'output': str(root), 'slotReasons': {'front': 'Front from scan order'}}
    orientation = {'rotate_clockwise': 90, 'verdict': 'GOOD', 'read_upright': ['Title']}
    events = []
    calls = []

    def worker(req, part, files, output, *args):
        assert files == [str(root / part / "Scan 001.tif")], (part, files)
        calls.append(part)
        if part == 'back' and not req.get('resumeFrom'):
            return {'part': part, 'scans': files, 'verdict': 'FAILED', 'why': ['fixture interruption']}
        destination = output / f'{part}.png'
        destination.write_bytes(b'component before finishing')
        return {'part': part, 'scans': files, 'path': str(destination), 'verdict': 'GOOD', 'upright': orientation}

    def run(req):
        with patch.object(bridge, 'facts_part', worker), patch.object(bridge, 'warm_up_text_recognition'), \
             patch.object(bridge, 'release_resolution', return_value=(1200, False)), \
             patch.object(bridge, 'emit', side_effect=lambda event, **values: events.append((event, values))):
            bridge.scan(req, rows, root / 'work')
        return Path(next(values['path'] for event, values in reversed(events) if event == 'destination'))

    first = run(request)
    assert calls == ['front', 'back'], calls
    assert 'NOT MADE: back' in events[-1][1]['message']
    (first / 'front.png').write_bytes(b'changed during finishing')
    calls.clear()
    second = run(dict(request, resumeFrom=str(first)))
    assert calls == ['back'], calls
    assert (second / 'front.png').read_bytes() == b'component before finishing'
    assert (first / 'front.png').read_bytes() == b'changed during finishing'
    report = json.loads((second / 'Studio-processing.json').read_text())
    front = next(file for file in report['outputs'] if file['part'] == 'front')
    assert front['assignmentEvidence'] == 'Front from scan order'
    assert front['upright'] == orientation

    unreadable = second / FOLDER / '0' / 'front.png'
    unreadable.chmod(0)
    try:
        calls.clear()
        continued = run(dict(request, resumeFrom=str(second)))
        assert calls == ['front'], calls
        assert (continued / 'back.png').read_bytes() == b'component before finishing'
        assert (continued / 'front.png').read_bytes() == b'component before finishing'
        assert any(event == 'log' and 'saved result could not be copied' in values['message']
                   for event, values in events)
    finally:
        unreadable.chmod(0o600)

    target = root / 'incompatible'
    target.mkdir()
    assert not ScanCheckpoint(target, recipe(dict(request, seamLevel=True), jobs)).recover(first, jobs)
    Path(rows[0]['path']).write_bytes(b'changed source')
    assert not ScanCheckpoint(target, recipe(request, jobs)).recover(first, jobs)
    assert not list(target.iterdir())

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    first, second = root / 'first', root / 'second'
    first.mkdir()
    second.mkdir()
    scan = root / 'gatefold.tif'
    scan.write_bytes(b'source')
    jobs = [('inside', [str(scan)])]
    settings = recipe({'format': 'vinyl'}, jobs)
    left, right = first / 'left.png', first / 'right.png'
    left.write_bytes(b'left panel')
    right.write_bytes(b'right panel')
    details = first / 'details'
    details.mkdir()
    (details / 'seam.png').write_bytes(b'seam evidence')
    panels = [{'path': str(left), 'part': 'insert_left'}, {'path': str(right), 'part': 'insert_right'}]
    result = {'part': 'inside', 'scans': [str(scan)], 'path': str(left),
              'panels': panels, 'seamDetails': str(details), 'verdict': 'GOOD'}
    ScanCheckpoint(first, settings).save(0, result)
    recovered = ScanCheckpoint(second, settings).recover(first, jobs)[0]
    assert recovered['path'] == recovered['panels'][0]['path'] == str(second / 'left.png')
    assert recovered['panels'][1]['path'] == str(second / 'right.png')
    assert (second / 'left.png').read_bytes() == b'left panel'
    assert (second / 'right.png').read_bytes() == b'right panel'
    assert (Path(recovered['seamDetails']) / 'seam.png').read_bytes() == b'seam evidence'

print('Scan resume: completed parts reused, failed parts retried, changed inputs rejected; evidence preserved.')

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    rows = []
    for number in (1, 2):
        source = root / f'booklet-{number}.tif'
        Image.new('RGB',(160,160),'white').save(source, dpi=(600,600))
        rows.append({'path': str(source), 'group': '1', 'part': 'insert'})
    events = []
    atlases = []
    checked = io.BytesIO()
    Image.new('RGB', (160, 160), 'white').save(checked, format='PNG', dpi=(600, 600))
    checked_png = checked.getvalue()

    def booklet_worker(req, part, files, output, work, *args):
        work.mkdir(parents=True)
        stitch = work / 'stitched.png'
        stitch.write_bytes(b'stitched source')
        atlases.append(stitch)
        destination = output / 'insert.png'
        destination.write_bytes(b'first crop')
        return {'part': part, 'scans': files, 'path': str(destination), 'verdict': 'GOOD', 'dpi': 600,
                'upright': {'verdict': 'GOOD', 'rotate_clockwise': 0},
                'booklet_stitch_work': str(work), 'booklet_stitch_check': {'path': str(stitch)}}

    def verify_booklet(result, **options):
        stitch = Path(result['booklet_stitch_check']['path'])
        image = Path(result['path'])
        assert stitch.read_bytes() == b'stitched source'
        assert not (image.parent / FOLDER / '0').exists()
        image.write_bytes(checked_png)
        result['paper_border_audit'] = {'status': 'verified'}

    with patch.object(bridge, 'facts_part', booklet_worker), patch.object(bridge, 'verify_paper_file', verify_booklet), \
         patch.object(bridge, 'warm_up_text_recognition'), patch.object(bridge, 'release_resolution', return_value=(600, False)), \
         patch.object(bridge, 'emit', side_effect=lambda event, **values: events.append((event, values))):
        bridge.scan({'format': 'vinyl', 'output': str(root)},rows,root / 'work')
    destination = Path(next(values['path'] for event, values in events if event == 'destination'))
    pending = destination / FOLDER / '0'
    assert (pending / 'insert.png').read_bytes() == checked_png
    assert 'booklet_stitch' not in (pending / 'result.json').read_text()
    assert not atlases[0].parent.exists()
    events.clear()
    with patch.object(bridge, 'facts_part', side_effect=AssertionError('unexpected fresh crop')), \
         patch.object(bridge, 'verify_paper_file', side_effect=AssertionError('lost overlap evidence')), \
         patch.object(bridge, 'release_resolution', return_value=(600, False)), \
         patch.object(bridge, 'emit', side_effect=lambda event, **values: events.append((event, values))):
        bridge.scan(dict(format='vinyl', output=str(root), resumeFrom=str(destination)), rows, root / 'again')
    resumed = Path(next(values['path'] for event, values in events if event == 'destination'))
    saved = json.loads((resumed / 'Studio-processing.json').read_text())['results'][0]
    assert saved['verdict'] == 'GOOD' and saved['paper_border_audit']['status'] == 'verified'
    assert saved['vinyl_export_check']['status'] == 'checked'
    assert (resumed / 'insert.png').read_bytes() == checked_png
    assert any(event == 'outputs' for event, _ in events)
    print('Booklet stitch available during final source check, then removed; resume uses checked PNG.')
