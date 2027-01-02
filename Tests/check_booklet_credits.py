"""Credit probes must agree across lines and reject noise, ties and deadlines."""
import json
import sys
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_leaf_orientation as leaf
from scan_leaf_orientation import booklet_direction, edge_print
from scan_vinyl_ocr import Reader
from scan_facts_route import face_orientation

page=np.zeros((900,900),np.uint8)
for y in range(10,140,20):
    page[y:y+9,200:710:2]=255

def words(lines):
    tsv=['header']+[f'5\t1\t1\t1\t{n%lines}\t1\t0\t0\t60\t10\t95\tword' for n in range(15)]
    return SimpleNamespace(returncode=0,stdout='\n'.join(tsv).encode())

with patch('shutil.which',return_value='ocr'), patch('subprocess.run') as run:
    assert edge_print(page*0) is None and not run.called
    for n in range(4):
        run.side_effect=[words(4),words(1)]
        assert edge_print(np.rot90(page,n))==n*90
    run.side_effect=[words(4),words(4)]
    assert edge_print(page) is None
    run.side_effect=subprocess.TimeoutExpired('ocr',3)
    assert edge_print(page) is None

# Read both plausible edges, even when one has more rows. A face cannot
# resolve contradictory credit blocks or an interrupted second reading.
two = page | np.rot90(page, 2)
uneven = two.copy()
uneven[-40:] = 0
fallback = Mock(return_value=90)
with patch.object(leaf, '_tesseract', return_value='ocr'), patch('subprocess.run') as run, \
        patch.object(leaf, 'portrait', return_value=180) as face:
    for sample in (two, uneven):
        for n in range(4):
            image = np.rot90(sample, n)
            run.side_effect = [words(4), words(1), words(4), words(1)]
            assert edge_print(image) is None
            run.side_effect = [words(4), words(1), words(4), words(1)]
            assert booklet_direction(image, fallback=fallback) is None
        run.side_effect = [words(4), words(1), words(1), words(4)]
        assert booklet_direction(sample, fallback=fallback) == 0
        run.side_effect = [words(4), words(1), subprocess.TimeoutExpired('ocr', 3)]
        assert booklet_direction(sample, fallback=fallback) is None
    face.assert_not_called()
    fallback.assert_not_called()
    assert booklet_direction(page*0, fallback=fallback) == 180
    face.return_value = None
    assert booklet_direction(page*0, fallback=fallback) == 90

# Reuse the original work item's deadline. Never give failed text recognition
# a fresh budget, and never decide from the first direction alone.
reader = Reader()
reader.end = 0.
with patch.object(leaf.scan_vinyl_ocr, 'current', return_value=reader), \
        patch.object(leaf, '_tesseract', return_value='ocr'), patch('subprocess.run') as run:
    assert booklet_direction(page, fallback=fallback) is None
    assert edge_print(page) is None
    assert face_orientation(page) is None
    run.assert_not_called()
    reader.end = time.monotonic() + 1
    run.return_value = SimpleNamespace(stdout='[{"roll":90,"confidence":0.95,"w":0.4}]')
    assert face_orientation(page) == 90
    assert 0 < run.call_args.kwargs['timeout'] <= 1
    reader.end = time.monotonic() + 40
    run.side_effect = subprocess.TimeoutExpired('face', leaf.scan_vinyl_ocr.VISION_LIMIT)
    assert face_orientation(page) is None
    assert run.call_args.kwargs['timeout'] == leaf.scan_vinyl_ocr.VISION_LIMIT
    reader.end = time.monotonic() + 1
    run.reset_mock()
    run.side_effect = [words(4), words(1)]
    assert edge_print(page) == 0
    assert all(0 < call.kwargs['timeout'] <= 1 for call in run.call_args_list)

# The Sleeve installation provides Node and word boxes, even on a Mac
# without a standalone tesseract command.
def local_result(lines):
    word = {'text': 'word', 'confidence': 93, 'bbox': {'x0': 0, 'y0': 0, 'x1': 40, 'y1': 17}}
    data = {'lines': [{'words': [word]*4} for _ in range(lines)]}
    return SimpleNamespace(returncode=0, stdout=json.dumps(data).encode())

with patch.object(leaf, '_tesseract', return_value=None), patch('os.access', return_value=True), \
        patch.object(Path, 'is_file', return_value=True), patch('subprocess.run') as run:
    run.side_effect = [local_result(4), local_result(1)]
    assert edge_print(page) == 0
    assert all(call.args[0][1].endswith('vision-compatible.cjs') for call in run.call_args_list)
    run.side_effect = [local_result(4), SimpleNamespace(returncode=1)]
    assert edge_print(page) is None

# A complete margin reading survives exhaustion of the full-page budget.
# Missing text allows the regular route, conflicting text vetoes a guess.
for turn in (0,90,180,270):
    with patch.object(leaf, '_margin_votes', return_value={turn}) as vote, \
            patch.object(leaf, '_edge_votes', return_value=set()):
        assert leaf.early_booklet_credit(page)==(True,turn)
        assert vote.call_count==1
    with patch.object(leaf, '_margin_votes', return_value={turn}), \
            patch.object(leaf, '_edge_votes', return_value={(turn+180)%360}):
        assert leaf.early_booklet_credit(page)==(True,None)
for evidence in (None,{0,180},set()):
    with patch.object(leaf, '_margin_votes', return_value=evidence):
        assert leaf.early_booklet_credit(page)==(evidence!=set(),None)
print('Booklet credits OK')

# Photographic grain crossing the brightness threshold lacks dark interline
# spaces. It must not spend the remaining time on a false block of credits.
texture = np.zeros_like(page)
texture[5:165, 200:710:20] = 255
for y in range(10, 160, 20):
    texture[y:y+9, 201:710:20] = 255
with patch.object(leaf, '_read_words', side_effect=AssertionError('texture read as credits')):
    assert leaf._edge_votes(texture, time.monotonic()+3) == set()
    with patch.object(leaf, '_margin_votes', return_value={270}):
        assert leaf.early_booklet_credit(texture) == (True, 270)

# Do not drop conflicting text when its last line ends at the sample boundary.
for last in (179, 180):
    stripe = np.zeros_like(page)
    for stop in range(last-60, last+1, 20):
        stripe[stop-9:stop, 200:710:2] = 255
    with patch.object(leaf, '_tesseract', return_value='ocr'), patch('subprocess.run') as run:
        run.side_effect = [words(4), words(1), words(4), words(1)]
        assert leaf._edge_votes(page | np.rot90(stripe, 2), time.monotonic()+3) is None
        assert run.call_count == 4
