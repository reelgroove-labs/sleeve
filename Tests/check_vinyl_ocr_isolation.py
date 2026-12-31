"""Simulate slow accurate Vision and verify orientation transfer on matching artwork."""
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1] / 'Resources'
sys.path[:0] = [str(root), str(root / 'Tools')]
import studio_bridge as bridge
from cd_ocr import recognize as local
import scan_vinyl_ocr as budget

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    cover, side, label = (work / name for name in ('cover', 'side', 'label'))
    for folder in (cover, side, label):
        folder.mkdir()
    slow = subprocess.TimeoutExpired('vision', 8)
    fast = subprocess.CompletedProcess([], 0, 'fast')
    with patch.object(subprocess, 'run', side_effect=[slow, fast, slow, fast]) as vision, \
         patch.object(local, 'recognize', return_value='backup') as fallback:
        assert budget.Reader(cover).read('ocr', ['p', '--boxes'], 8) == 'backup'
        reader = budget.Reader(side)
        assert reader.read('ocr', ['p', '--fast-boxes'], 8) == 'fast'
        assert reader.read('ocr', ['p'], 8) == 'backup'
        assert budget.Reader(label).read('ocr', ['p', '--fast-boxes'], 8) == 'fast'
        assert vision.call_count == 4 and fallback.call_count == 2

    pattern = np.random.default_rng(42).integers(0, 256, (360,360), dtype=np.uint8)
    tile = Image.fromarray(pattern).resize((1080,1080)).convert('RGBA')
    record = Image.new('RGBA', (3420,3420), 'black')
    record.paste(tile, (1170,1170))
    record.save(side/'record.png', dpi=(300,300))
    tile.transpose(Image.Transpose.ROTATE_90).save(label/'label.png', dpi=(300,300))
    plate = dict(path=str(side/'record.png'),part='sidea',verdict='GOOD',
                 upright=dict(verdict='GOOD',read_upright=['tracklist']))
    loose = dict(path=str(label/'label.png'),part='labelb',verdict='DOUBT',
                 why=['which way is up: timeout','weak edge'])
    assert not bridge.orient_record_from_label(plate, loose, reverse=True)
    loose['part'] = 'labela'
    plate['verdict'] = 'DOUBT'
    assert not bridge.orient_record_from_label(plate, loose, reverse=True)
    plate['verdict'] = 'GOOD'
    assert bridge.orient_record_from_label(plate, loose, reverse=True)
    assert loose['why'] == ['weak edge'] and loose['verdict'] == 'DOUBT'
    with Image.open(loose['path']) as corrected:
        assert np.array_equal(np.asarray(tile), np.asarray(corrected))
print('Vision isolation, matched orientation, side and unrelated warnings passed.')
