"""Reject accidental use of the Mac's Python or a different image library."""
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import cv2
import numpy
import PIL
from PIL import Image
import scipy
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

root = Path(sys.executable).resolve().parents[1]
if platform.machine() != 'arm64' or sys.version_info[:3] != (3, 11, 18):
    raise SystemExit('Expected the arm64 build of Python 3.11.18')
for name, module, expected in (
        ('opencv-python-headless', cv2, '4.12.0.88'),
        ('numpy', numpy, '2.0.2'), ('Pillow', PIL, '11.3.0'), ('scipy', scipy, '1.15.3')):
    if not Path(module.__file__).resolve().is_relative_to(root) or version(name) != expected:
        raise SystemExit(f'Expected the bundled {name} {expected}')
if cv2.__version__ != '4.12.0':
    raise SystemExit('OpenCV import does not match the wheel')
print('Sleeve image components ready:', platform.python_version(), cv2.__version__,
      numpy.__version__, PIL.__version__, scipy.__version__)
