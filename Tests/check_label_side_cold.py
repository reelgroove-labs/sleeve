"""All rotations share a timeout. On a stalled Vision reader, use local OCR."""
from pathlib import Path
from unittest.mock import patch
import os, sys, subprocess, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
from PIL import Image
import scan_slots as V
d = tempfile.mkdtemp(); p = os.path.join(d, 'label.png')
img = np.full((1300, 1300, 3), 30, np.uint8); cv2.circle(img, (650, 650), 580, (90, 90, 90), -1)
Image.fromarray(img).save(p, dpi=(300, 300))
circle = (55.0, 55.0, 49.0)
import scan_vinyl_ocr as budget
import scan_upright as upright
from cd_ocr import recognize as local

reading='1.0\tSIDE A\t0.1,0.9;0.5,0.9;0.5,0.8;0.1,0.8\n'
with patch.object(subprocess,'run',side_effect=subprocess.TimeoutExpired('vision',8)) as vision, \
     patch.object(local,'recognize',return_value=reading) as fallback:
    assert V.label_side(p,circle)=='sidea'
    assert vision.call_count==1 and vision.call_args.kwargs['timeout']<=8
    assert fallback.call_count==8
    assert len({call.kwargs['deadline'] for call in fallback.call_args_list})==1
    assert V.label_side(p,circle)=='sidea' and vision.call_count==1

with patch.object(local,'recognize',return_value=None) as missing:
    assert V.label_side(p,circle) is None and missing.call_count==1

# Remaining allowance is shared across nested reads and worker processes.
work=Path(d)/'worker'
work.mkdir()
with patch.object(budget.time,'monotonic',return_value=10) as clock, \
     patch.object(subprocess,'run',return_value=subprocess.CompletedProcess([],0,reading)) as vision, \
     patch.object(local,'recognize',return_value=reading) as fallback:
    first=budget.Reader(work)
    assert first.read('reader',[p,'--boxes'],8)==reading
    clock.return_value=43
    second=budget.Reader(work)
    assert second.read('reader',[p,'--boxes'],8)==reading
    assert fallback.call_args.kwargs['deadline']==55 and vision.call_count==1
    clock.return_value=55
    assert first.read('reader',[p,'--boxes'],8)=='' and (work/'ocr-expired').exists()
    assert fallback.call_count==1 and vision.call_count==1

# No fresh timeout and no direction inferred from a partial sweep.
now=[0.]
def consume(*args,**kwargs):
    now[0]+=10.
    return reading
budget._sources.clear()
with patch.object(budget.time,'monotonic',side_effect=lambda:now[0]), patch.object(local,'recognize',side_effect=consume) as read:
    assert V.label_side(p,circle) is None and read.call_count==5

with patch.object(budget,'_worker',budget.Reader()), \
     patch.object(subprocess,'run',side_effect=subprocess.TimeoutExpired('vision',8)), \
     patch.object(local,'recognize',side_effect=OSError('reader unavailable')):
    assert upright.read_boxes(p)==''
    assert upright.ocr_unavailable()
    orientation=upright.disc_angle(p,['Artist','Album'],5,record_side='b')
    assert not upright._clear(orientation,['Artist','Album'])

# unread side, already in a side slot: stays there, with a note
V.label_side = lambda s, c: None
named = [['sidea', ['/x/Scan 8.jpeg'], 'rim'], ['sideb', ['/x/Scan 12.jpeg', '/x/Scan 16.jpeg'], 'rim']]
out = V.place_label_scans(named, {'/x/Scan 16.jpeg': circle}, {})
b = next(x for x in out if x[0] == 'sideb')
assert '/x/Scan 16.jpeg' in b[1] and 'Scan 16.jpeg is a separate scan of a label whose side could not be read' in b[2], b
print('Shared OCR budget, local fallback, incomplete reading and slot explanation passed.')
