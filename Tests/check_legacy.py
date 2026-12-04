"""Files from before 0.5.70 are still read: folder files, verdicts, the arrangement and colour copies."""
import json, os, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / 'Resources/Tools'), str(root / 'Resources')]
import scan_legacy as L, scan_facts_route as F, scan_cd_route as C, scan_stitch as S, studio_bridge as B

d = Path(tempfile.mkdtemp()); scan = d / 'Scan 1.png'; scan.write_bytes(b'x')
for R in (F, C):
    (d / '.sleeve-beslissingen.json').write_text(json.dumps({R.key_for([str(scan)]): {'part': 'front', 'decision': {'rotate': 90}, 'files': R.fingerprint([str(scan)])}}))
    assert R.remembered(str(d), [str(scan)]) == {'rotate': 90}, R.__name__
    R.save_decision(str(d), [str(scan)], 'front', {'rotate': 180})
    assert (d / '.sleeve-decisions.json').exists() and R.remembered(str(d), [str(scan)]) == {'rotate': 180}
    (d / '.sleeve-decisions.json').unlink()
(d / '.sleeve-glas.json').write_text(json.dumps({'scan_size': [10, 14], 'pattern': [[1.0]]}))
assert S.glass_load(str(d / S.GLASS_FILE), {0: (10, 14)}, [0])['pattern'] == [[1.0]]
(d / 'Studio-verwerking.json').write_text(json.dumps({'route': 'feiten', 'format': 'cd-digipak', 'release_dpi': 600, 'results': [{'path': str(scan), 'verdict': 'TWIJFEL'}]}))
assert B.run_facts(d) == ('cd-digipak', 600.0) and B.side_result_for(d, scan)['verdict'] == 'DOUBT'
(d / '.anouk-referenties.json').write_text(json.dumps({'note': 'kept'}))
B.remember_layout([{'path': str(scan), 'reference': False}], [])
assert json.loads((d / '.sleeve-references.json').read_text())['note'] == 'kept'
print('Files from before 0.5.70: decisions, glass light, results and arrangement are still read.')
