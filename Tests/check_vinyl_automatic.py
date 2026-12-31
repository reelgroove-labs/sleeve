"""Automatic vinyl jobs publish each record with its final path and source."""
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources'))
import studio_bridge as bridge


assert bridge.release_format({'format': 'auto'}, ['front', 'sidec']) == 'vinyl'
assert bridge.release_format({'format': 'auto'}, ['labeld']) == 'vinyl'
assert bridge.release_format({'format': 'auto'}, ['front']) == ''
assert bridge.release_format({'format': 'auto'}, ['cd1', 'sidea']) == 'cd'
assert bridge.release_format({'format': 'cd'}, ['labela']) == 'cd'
assert bridge.release_format({'format': 'auto', 'packaging': 'maxi'}, ['sidea']) == 'cd-maxi'
with patch.object(bridge, 'release_is_cd', return_value=True):
    assert bridge.release_format({'format': 'auto', 'discogs': 'example', 'packaging': 'jewel'}, ['labela']) != 'vinyl'


def check_assignment(root, template, *, swapped=True, resume=None):
    rows = []
    for slot in ('sidea', 'sideb'):
        source = root / f'scan_{slot}_label_01.tif'
        if not resume:
            source.write_bytes(slot.encode())
        rows.append(dict(part=slot, group=slot, path=str(source)))
    req = dict(format='auto', inputs=rows, output=str(root))
    if resume:
        req['resumeFrom'] = str(resume)

    def worker(request, part, files, output, work, decision, fmt, *args, **kwargs):
        assert request['format'] == fmt == 'vinyl'
        is_side = part.startswith('side')
        assert not (resume and is_side), 'saved side was not recovered'
        path = output / (template.format(scan=Path(files[0]).stem, part=part) if is_side else part + '.png')
        image = Image.new('RGBA', (401, 401))
        draw = ImageDraw.Draw(image)
        colour = 'red' if files == [rows[0]['path']] else 'blue'
        draw.ellipse((0, 0, 400, 400), fill=colour)
        # Label A is intentionally too wide at the centre, so a real
        # final comparison must change the verdict after its first preview.
        radius = 40 if part == 'labela' else 36
        draw.ellipse((200-radius, 200-radius, 200+radius, 200+radius), fill=(0, 0, 0, 0))
        image.save(path, dpi=(254, 254))
        result = dict(path=str(path), part=part, scans=files, dpi=254, why=[], verdict='GOOD')
        if is_side:
            letter = bridge.OTHER_SIDE[part][-1] if swapped else part[-1]
            result.update(side_on_label=letter, namesApplied='{scan}' not in template,
                          vinyl_label_spindle=dict(diameter_mm=7.3))
            if swapped:
                result.update(why=['the label says side ' + letter.upper()], verdict='DOUBT')
        return result

    with patch.object(bridge, 'EVENT_STREAM', io.StringIO()) as events, \
         patch.object(bridge, 'JOB_OUTPUTS', {}) as outputs, \
         patch.object(bridge, 'facts_part', worker), \
         patch.object(bridge, 'release_resolution', return_value=(254, False)), \
         patch.object(bridge.subprocess, 'run', return_value=bridge.subprocess.CompletedProcess([], 0, '', '')):
        bridge.scan(req, rows, root / 'work')
        bridge.audit_files(req, list(outputs.values()), 'scan')
        messages = [json.loads(line) for line in events.getvalue().splitlines()]
        folder = Path(next(row['path'] for row in messages if row['event'] == 'destination'))
        report = json.loads((folder / 'Studio-processing.json').read_text())
        assert report['format'] == 'vinyl'
        assert len(outputs) == 4 and outputs == {row['path']: row for row in report['outputs']}
        assert all(r['vinyl_export_check']['status'] == 'checked' for r in report['results'])
        assert next(r for r in report['results'] if r['part'] == 'labela')['verdict'] == 'DOUBT'
        assert not any('the label says side' in row.get('message', '') for row in messages)
        for entry in messages:
            for item in entry.get('files', []):
                slot = 'side' + item['part'][-1]
                source = next(r['path'] for r in rows if r['part'] == (bridge.OTHER_SIDE[slot] if swapped else slot))
                assert item['source'] == source and item['scans'] == [source], item
                if item['part'].startswith('side'):
                    assert item['verdict'] == 'GOOD'
                    assert Path(item['path']).name == template.format(scan=Path(source).stem, part=slot)
                    with Image.open(item['path']) as image:
                        assert image.getpixel((200, 80))[:3] == ((255, 0, 0) if source == rows[0]['path'] else (0, 0, 255))
        return folder


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for template in ('{scan}_{part}.png', 'release_{part}.png', '{part}_release.png'):
        first = check_assignment(root, template)
        check_assignment(root, template, resume=first)
    first = check_assignment(root, '{scan}_{part}.png', swapped=False)
    # A previous Automatic run can have a blank format in its report.
    report = first / 'Studio-processing.json'
    data = json.loads(report.read_text())
    report.write_text(json.dumps(dict(data, format='')))
    retry, dpi = bridge.earlier_facts(dict(format='auto', earlier=[data['outputs'][0]['path']]))
    assert (retry['format'], dpi) == ('vinyl', 254)

print('Automatic vinyl, final checks, side swaps with original and Discogs names, and resume passed.')
