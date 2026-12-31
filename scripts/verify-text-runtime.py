"""Exercise both offline recognition protocols without any user installations."""
from pathlib import Path
import cv2 as cv
import json
import numpy as np
import os
import subprocess
import sys
import tempfile

root = Path(sys.argv[1]).resolve()
node, reader = root/'node', root/'vision-compatible.cjs'
env = dict(PATH='/usr/bin:/bin', LANG='en_US.UTF-8')
def out(*cmd, **kwargs):
    return subprocess.check_output(cmd, timeout=30, env=env, **kwargs).decode()

with tempfile.TemporaryDirectory(prefix='Offline reader ') as work:
    env.update(HOME=work, TMPDIR=work, SLEEVE_CD_OCR_DIR=work)
    source = Path(work)/'Name with spaces.png'
    test = np.full((220, 1000), 255, np.uint8)
    cv.putText(test, 'SLEEVE MUSIC', (60, 145), cv.FONT_HERSHEY_SIMPLEX, 3.5, 0, 7, cv.LINE_AA)
    source.write_bytes(cv.imencode('.png', test)[1].tobytes())
    if out(node, '-p', 'process.version + " " + process.arch').strip() != 'v22.24.0 arm64':
        raise SystemExit('Incorrect text recognition runtime')
    data = json.loads(out(node,reader,source))
    if not any('SLEEVE' in line['text'] for line in data['lines']):
        raise SystemExit('CD text recognition did not read the sample')
    table = out(root/'tesseract', 'stdin', 'stdout', '--psm', '11', 'tsv', input=source.read_bytes())
    if not table.startswith('level\tpage_num\t') or '\tSLEEVE' not in table:
        raise SystemExit('Word box recognition did not read the sample')
    if (root/'eng.traineddata').exists():
        raise SystemExit('OCR cache must not modify the signed application')
print('Offline CD and label recognition and word boxes are ready.')
