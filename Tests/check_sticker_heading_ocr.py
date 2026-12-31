"""Dark stickers need two distinct lines agreeing on a single direction."""
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_vinyl_ocr as budget
from scan_facts_route import dark_sticker_headings

with tempfile.TemporaryDirectory() as work, patch.object(budget, 'current') as current:
    im = np.full((400,650,4), 35, np.uint8)
    words = ['Artist', 'The Album']
    def check(text):
        current.return_value.read.return_value = text
        return dark_sticker_headings(im, words, work)
    line = '90\t0.5\tArtist\n'
    pair = line+'90\t0.5\tThe Album\n'
    assert check(pair) == (90,['Artist','The Album'])
    assert not check(line)
    assert not check(line+'180\t0.5\tThe Album\n')
    assert not check(pair+pair.replace('90','270'))
    assert not check('90\t0.5\tArtist The Album\n')
    assert (im==35).all()
print('Sticker heading checks passed.')
