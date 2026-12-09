"""Note when only fast reading was possible (0.5.60). When the accurate text model of macOS does not work, Sleeve
reads fast (CPU). Orientation and side are then less certain, which is stated in the outcome (ocr_fast_only + text
in 'applied'). Read with the accurate model: no note."""
import os, sys, tempfile, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources', 'Tools'))
import scan_upright as R, scan_facts_route as FR
img = np.full((120, 700, 3), 255, np.uint8); cv2.putText(img, 'Jerusalem 3:55', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
R.FAST_READS = 0; R.accurate_is_slow = lambda: True
lines = R.ocr_lines(img)
assert lines and R.FAST_READS >= 1, (lines, R.FAST_READS)
res = {'applied': 'x'}; FR.note_fast_reading(res)
assert res.get('ocr_fast_only') and 'fast mode only' in res['applied'], res
R.FAST_READS = 0; res2 = {}; FR.note_fast_reading(res2)
assert 'ocr_fast_only' not in res2, res2
print('read in fast mode only: reported in the result; otherwise no message')

# The note can be omitted for a fast candidate only after an independent tracklist read.
R.TESSERACT_RECORD = True
unconfirmed = {'upright': {'read_upright': ['direction from 3 lines']}}
FR.note_fast_reading(unconfirmed)
assert unconfirmed['ocr_fast_only'], unconfirmed
confirmed = {'upright': {'read_upright': ['tracklist confirmed with Tesseract: Hail, Who Cares']}}
FR.note_fast_reading(confirmed)
assert confirmed['ocr_precision'] == 'tesseract-tracklist' and 'ocr_fast_only' not in confirmed, confirmed
