"""Only recut a plain margin when the overlapping scan disproves a shadow."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources' / 'Tools'))
from scan_vinyl_overlap import plain_trim

ink = np.full((28, 3000, 3), [50, 150, 210], dtype=np.uint8)
coverage = np.ones(3000, bool)
donor = [('second.tif', ink, coverage)]
shadow = ink.copy()
shadow[:5, 1470:1600] = [70, 72, 81]
mark = plain_trim(shadow, donor, 10)
assert mark and 5 <= mark['pixels'] <= 8
assert plain_trim(ink, donor, 10) is None
assert plain_trim(shadow, [], 10) is None
assert plain_trim(shadow, [('same.tif', shadow, coverage)], 10) is None
assert plain_trim(shadow, [('gap.tif', ink, ~coverage)], 10) is None
for colour in (0, 255, [90, 90, 90]):
    text = shadow.copy()
    text[3:7, 211:225] = colour
    assert plain_trim(text, donor, 10) is None
print('PASS: confirmed shadow only, ink and missing evidence protected')
