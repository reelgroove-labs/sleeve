"""A barcode on a confirmed maxi flap belongs to the front, even on a tight scan."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_cd import Scan, frame_limited_maxi_pair

front=Scan('a.bmp',148.4,115.1,cover=245,cover_mm=(131.,130.),on_glass=True,frame_mm=(153.3,120.1))
insert=Scan('b.bmp',123.5,120.5,frame_mm=(123.5,120.5))
release={'packaging':'maxi','barcodes':['0743217813826']}

with patch('scan_loose_maxi.flap_barcodes',return_value=['743217813826']):
    assert frame_limited_maxi_pair([insert,front],release)==(front,insert)
    insert.frame_mm=(123.5,124.5)
    assert frame_limited_maxi_pair([front,insert],release) is None
    insert.frame_mm=(123.5,120.5)
    insert.cover=front.cover
    assert frame_limited_maxi_pair([front,insert],release) is None
    insert.cover=0
with patch('scan_loose_maxi.flap_barcodes',return_value=[]):
    assert frame_limited_maxi_pair([front,insert],release) is None

print('Compact maxi roles require matching artwork, flap barcode and paired dimensions.')
