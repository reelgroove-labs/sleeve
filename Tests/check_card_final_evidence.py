"""Regression checks for saved straight cards. No external scans needed."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_card_final_evidence import panel_boundary, ink_clearance, confirm_saved_card


class FinalCard(unittest.TestCase):
    def test_shadow(self):
        for soft in (False, True):
            band = np.full((125, 2900, 3), (195, 155, 175), np.uint8)
            self.assertIsNone(panel_boundary(band, 60, 24))
            if soft:
                band[36:58] = (120, 80, 100)
                band[58:, ::2] = 80
                band[58:, 1::2] = 140
            else:
                band[39:56] = 20
                band[56:] = 224
            self.assertIsNotNone(panel_boundary(band, 60, 24))
            for cut in (48, 74, 84):
                self.assertIsNone(panel_boundary(band, cut, 24))
            band[:, 800:1050] = band[0, 0]
            self.assertIsNone(panel_boundary(band, 60, 24))

    def test_ink(self):
        image = np.full((100, 320, 4), 240, np.uint8)
        image[:, :, 3] = 255
        image[0, :, 3] = 215
        image[7:22, 154:166, :3] = 20
        raw = np.pad(image[:, :, :3], ((20,20),(20,20),(0,0)), constant_values=240)
        source = raw, np.ones(raw.shape[:2], bool), 20
        edges = [SimpleNamespace(depth=np.zeros(320))]*4
        mark = dict(side='top', span_px=[154,166], gap_mm=7/24,
                    source_glyph_gap_mm=7/24, kind='tight_margin')
        def check():
            return ink_clearance(image, source, edges, mark, 24)
        self.assertEqual(check(), 7)
        raw[18, 175] = 0
        self.assertIsNone(check())
        raw[18, 175] = 240
        image[8, 155, 3] = 0
        self.assertIsNone(check())
        image[8, 155, 3] = 255
        image[7:15, :, :3] = 240
        self.assertIsNone(check())

    def test_conflicting_checks(self):
        audit = dict(status='conflict', saved_png_recheck=True,
                     findings=[dict(side='right', kind='missing_paper')])
        text = dict(status='doubt', findings=[dict(kind='tight_margin')])
        self.assertEqual(confirm_saved_card(None, ['scan'], 600, audit, text, ()), (audit, text))


if __name__ == '__main__':
    unittest.main()
