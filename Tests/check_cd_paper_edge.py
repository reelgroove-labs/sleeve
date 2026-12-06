"""Preserve printed CD artwork when the legacy shadow trim runs too deep."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
from scan_cd_paper_edge import recover_print_margin

ppm = 600 / 25.4
bounds = (100, 100, 500, 500)
image = np.full((600, 600, 3), 245, dtype=np.uint8)
image[100:500, 100:500] = (40, 100, 215)

assert recover_print_margin(image, bounds, (12, 12, 12, 12), ppm) is None
trimmed, offsets = recover_print_margin(image, bounds, (12, 12, 37, 12), ppm)
assert all(abs(value - 12) <= 1 for value in trimmed), (trimmed, offsets)

# Same deep trim with lid-coloured pixels: no evidence of lost artwork.
image[100:500, 100:500] = 220
assert recover_print_margin(image, bounds, (12, 12, 37, 12), ppm) is None
print('CD paper edges: strong print survives a deep trim, normal crops stay unchanged.')
