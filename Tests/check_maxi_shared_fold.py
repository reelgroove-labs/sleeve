"""Two-source fold check, native recovery and isolated provisional checkpoints."""
from pathlib import Path
import copy
import os
import sys
import tempfile
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_checkpoint import ScanCheckpoint
import scan_maxi_shared_fold as shared

ppm = 22.
x = np.arange(145)
origin = 60
gap = np.array([34, 34])
flat = np.full((300, 145, 3), 180, np.uint8)
flat[:, x > 77] = 224
assert shared.fit_crease(flat, gap, origin, ppm) is None
flat[:, 76:82] = 91
assert shared.fit_crease(flat, gap, origin, ppm) is None
assert shared.print_boundary(flat, gap, origin, ppm, np.array([17, 18])) is None

# The white inset is clean up to the relief even if the other face is dark.
boundary, ridge = np.array([14, 14]), np.array([23, 23])
faces = np.full((300, 145, 3), 241, np.uint8)
faces[:, :origin+17] = [86, 34, 20]
assert shared.margin_evidence(faces, origin, gap, boundary, ridge, ppm, 'insert') == 'blank'
assert shared.margin_evidence(faces, origin, gap, boundary, ridge, ppm, 'front') == 'recover'
# Its existing printed edge is defensible but adding the whole strip would
# introduce an unrelated dark edge from the other face. Preserve DOUBT.
faces[:, origin+17:] = [220, 183, 162]
assert shared.margin_evidence(faces, origin, gap, boundary, ridge, ppm, 'insert') == 'foreign'

with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    inputs, job, resume = [root/name for name in ('sources', 'run', 'resumed')]
    for path in (inputs, job, resume):
        path.mkdir()
    raw = np.random.default_rng(42).integers(0, 65535, (150, 400, 3), dtype=np.uint16)
    rasters = {}
    records = []
    geometry = {}
    for part, side, x0, width in [('front', 'right', 10, 160), ('insert', 'left', 184, 155)]:
        source = inputs/(part+'.tif')
        cv.imwrite(str(source), raw)
        im = cv.cvtColor(raw[12:122, x0:x0+width], cv.COLOR_BGR2BGRA)
        rasters[part] = im
        file = job/(part+'.png')
        cv.imwrite(str(file), im)
        records.append(dict(path=str(file), part=part, scans=[str(source)], dpi=600,
                            verdict='DOUBT', choices=['keep'], applied='Open fold',
                            why=[f'the raw scan does not uniquely confirm the {side} panel fold'],
                            maxi_source_geometry=[dict(side=side, kind='panel_fold', status='unmeasured')]))
        # The same physical boundary is at x=176.5; dividing pixels between
        # the two panels restores seven source columns to each.
        geometry[part] = (np.array([7., 7.]), np.float64([[1, 0, x0], [0, 1, 12], [0, 0, 1]]))
    by_part = {r['part']: r for r in records}
    recovered = shared.recover_edge(by_part['front'], *geometry['front'], ppm)
    assert recovered.dtype == np.uint16
    assert np.array_equal(recovered[:, :160], rasters['front'])
    assert np.array_equal(recovered[:, 160:, :3], raw[12:122, 170:177])
    assert shared.recover_edge(by_part['front'], np.array([-1., 4.]), geometry['front'][1], ppm) is None
    assert shared.recover_edge(by_part['front'], np.array([1., 4.]),
                               np.float64([[1,0,24],[0,1,16],[0,0,1]]), ppm) is None
    recovered = shared.recover_edge(by_part['insert'], *geometry['insert'], ppm)
    assert np.array_equal(recovered[:, 7:], rasters['insert'])
    assert np.array_equal(recovered[:, :7, :3], raw[12:122, 177:184])
    assert shared.reconcile([records[0]]) == []
    good = copy.deepcopy(records)
    good[0]['maxi_source_geometry'][0]['status'] = 'worn_trim_confirmed'
    with patch.object(shared, 'shared_geometry', side_effect=AssertionError('protected fold reopened')):
        assert shared.reconcile(good) == []
        duplicate = copy.deepcopy(records)
        duplicate[1]['scans'] = duplicate[0]['scans']
        assert shared.reconcile(duplicate) == []
    # Interrupted runs store separate copies of the provisional PNGs. The
    # final reconciliation cannot silently change these checkpoint pixels.
    jobs = [(r['part'], r['scans']) for r in records]
    settings = {'settings': {'format': 'cd-maxi'}}
    checkpoint = ScanCheckpoint(job, settings)
    for i, record in enumerate(records):
        checkpoint.save(i, record)
    secondary = 'the photo did not confirm the orientation'
    records[1]['why'].append(secondary)
    with patch.object(shared, 'shared_geometry', return_value=(geometry, np.array([14, 14]), dict(front='recover', insert='recover'))), \
         patch.object(shared, 'audit_final_png', return_value={'status':'no_step'}):
        original_replace = os.replace
        def fail_second(source, dest):
            if Path(source).name == 'insert.png':
                raise OSError('simulated replacement failure')
            return original_replace(source, dest)
        with patch.object(os, 'replace', fail_second):
            try:
                shared.reconcile(records)
            except OSError:
                pass
            else:
                raise AssertionError('second replacement was expected to fail')
        for r in records:
            assert np.array_equal(cv.imread(r['path'], -1), rasters[r['part']])
            assert r['verdict'] == 'DOUBT'
        assert len(shared.reconcile(records)) == 2
        assert records[0]['verdict'] == 'GOOD'
        assert records[1]['verdict'] == 'DOUBT' and records[1]['why'] == [secondary]
        assert shared.reconcile(records) == []
        restored = ScanCheckpoint(resume, settings).recover(job, jobs)
        assert len(restored) == 2
        for r in restored.values():
            assert np.array_equal(cv.imread(r['path'], -1), rasters[r['part']])
        assert len(shared.reconcile(list(restored.values()))) == 2
        for i, r in restored.items():
            assert np.array_equal(cv.imread(r['path'], -1), cv.imread(records[i]['path'], -1))
print('Shared fold guards, native restoration, rollback and resume OK')
