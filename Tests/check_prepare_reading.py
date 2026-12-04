"""macOS threw its accurate text model away (disk nearly full): Sleeve waits until it is prepared again and then reads
accurately, also when two parts need it at once. Only if it really hangs, fast mode for 10 minutes."""
import os, sys, tempfile, time, threading, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources', 'Tools'))
import scan_upright as R
os.environ.pop('SLEEVE_OCR_ACCURATE_WAIT', None)
img = np.full((120, 700, 3), 255, np.uint8); cv2.putText(img, 'Jerusalem 3:55', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
with tempfile.TemporaryDirectory() as d:
    R.SLOW_FLAG, R.DEAD_FLAG, R.PREPARE_LOCK = (os.path.join(d, n) for n in ('slow', 'dead', 'lock'))
    R.OCR = os.path.join(d, 'ocr')

    def reader(prepared, seconds):
        """A stand-in for sleeve_ocr: accurate reading answers only when one call was given this many seconds."""
        open(R.OCR, 'w').write(f'#!/bin/sh\nif [ "$2" = --boxes ]; then [ -e {d}/{prepared} ] || sleep {seconds}; touch {d}/{prepared}; '
                               'printf "1\\taccurate\\t0,1;1,1;1,0;0,0\\n"; else printf "1\\tfast\\t0,1;1,1;1,0;0,0\\n"; fi\n')
        os.chmod(R.OCR, 0o755)

    reader('one', 11)
    got = []
    both = [threading.Thread(target=lambda: got.append(R.ocr_lines(img)[0]['text'])) for _ in range(2)]
    [t.start() for t in both]; [t.join() for t in both]
    assert got == ['accurate', 'accurate'] and R.FAST_READS == 0 and not os.path.exists(R.SLOW_FLAG), (got, R.FAST_READS)

    reader('two', 60); R.PREPARE_WAIT = 2
    t0 = time.time(); text = R.ocr_lines(img)[0]['text']
    assert text == 'fast' and R.FAST_READS == 1 and R.accurate_is_slow() and time.time() - t0 < 25, (text, time.time() - t0)
    t0 = time.time(); assert R.ocr_lines(img)[0]['text'] == 'fast' and time.time() - t0 < 5
print('reading model being prepared: waits and reads accurately; really hanging: fast mode')
