"""A failed part is retried and completed output is recovered before final adjustments."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys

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

print('Scan resume: completed parts reused, failed parts retried, changed inputs rejected; evidence preserved.')
