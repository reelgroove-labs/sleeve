"""Printed digits must survive the cut. Protect dark artwork and ambiguous credits."""
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_vinyl_jacket import adjusted_quad, barcode_margin, dark_margin, protect_print, warp_jacket
from scan_vinyl_final import audit_export, barcode_checks, paper_checks
from scan_leaf_orientation import booklet_direction, margin_credit

for p in (12,24):
    z=np.full((14*p,160*p,3),23,np.uint8)
    edge=3*p
    a=55*p
    z[p:,a:a+36*p]=245
    for i in range(30):
        x=a+(i+3)*p
        z[edge+3*p:,x:x+p//3]=20
        z[edge-p//2:edge+2*p,x:x+p//4]=20
    evidence={}
    extension=barcode_margin(z,edge,p,evidence=evidence)
    assert extension>p//2 and evidence['ink_outside_px']==p//2
    for turns in range(4):
        item=dict(part='back',upright=dict(rotate_clockwise=90*turns),
                  vinyl_barcode_fields=dict(top=evidence))
        def saved(y):
            return Image.fromarray(np.rot90(z[y:],-turns))
        check={}
        assert barcode_checks(saved(edge-extension),item,p,check) is None
        assert list(check['barcode_margin_px'].values())==[extension-p//2]
        # A later trim can undo an initially successful recovery.
        with patch.dict(evidence,extension_px=extension):
            assert 'barcode' in paper_checks(saved(edge),item,p,{})
            # Even a clear white margin followed by the bars themselves
            # is not evidence that the printed number survived.
            assert 'barcode' in paper_checks(saved(edge+2*p),item,p,{})
            assert 'barcode' in paper_checks(saved(edge+3*p-p//2),item,p,{})
            assert not paper_checks(saved(edge-extension+1),item,p,{})
        assert 'barcode' in paper_checks(saved(edge),item,p,{})
        assert not barcode_checks(saved(edge),{},p,{})
        assert 'barcode' in barcode_checks(Image.new('RGB',saved(edge).size,'white'),item,p,{})
        # A saved quarter-turn must still check the actual printed number,
        # including older reports with a decision but no upright record.
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'jacket.png'
            rotated=dict(part='back',verdict='GOOD',dpi=p*25.4,path=str(path),
                         decision={'rotate':90*turns},vinyl_barcode_fields=dict(top=evidence))
            saved(edge-extension).save(path)
            assert audit_export(rotated) is None
            assert rotated['vinyl_export_check']['status']=='checked'
            saved(edge+2*p).save(path)
            before=path.read_bytes()
            assert 'barcode' in audit_export(rotated)
            assert rotated['vinyl_export_check']['status']=='review' and path.read_bytes()==before
    clear={}
    assert barcode_margin(z,edge-p,p,evidence=clear)==0 and not clear
    z[edge+3*p:]=245
    assert barcode_margin(z,edge,p)==0
    assert dark_margin(z,edge,p)==0
    z[:]=23
    z[:edge+p//4]=(160,105,135)
    assert p//4<=dark_margin(z,edge,p)<=p//2
    z[edge:]=23
    assert dark_margin(z,edge,p)==0

# A safe second extension can be shorter than the preferred padding.
# If even that exposes a missing scan pixel, preserve the original cut
# and keep the evidence for the final PNG check.
p=24
edge=3*p
width=80*p
cover=np.full((24*p,width+2*edge,4),255,np.uint8)
for i in range(30):
    x=edge+(i+18)*p
    cover[edge+3*p:edge+9*p,x:x+p//3,:3]=20
    cover[edge-p//2:edge+2*p,x:x+p//4,:3]=20
cover[:edge-20,:,:3]=(175,125,155)
corners=np.float32([(edge,edge),(edge+width-1,edge),
                    (edge+width-1,20*p-1),(edge,20*p-1)])
lines=[(np.array(v),0) for v in [(0,1),(-1,0),(0,-1),(1,0)]]
for limit in (20,13):
    cover[:edge-limit,:,3]=0
    fields={}
    shifts=protect_print(cover,corners,lines,np.zeros((4,2)),p,barcodes=fields)
    expected=p//2+round(.23*p) if limit==20 else 0
    assert fields['top']['extension_px']==expected
    assert np.all(shifts[0]==-expected)
    assert fields['top']['ink_outside_px']==p//2
    item=dict(vinyl_barcode_fields=json.loads(json.dumps(fields)))
    output=io.BytesIO()
    Image.fromarray(warp_jacket(cover,adjusted_quad(corners,lines,shifts))).save(output,'PNG')
    with Image.open(output) as out:
        warning=barcode_checks(out,item,p,{})
        assert bool(warning)==(expected==0)
cover[:edge,:,3]=255
cover[:edge-16,:edge+8,:3]=(175,125,155)
cover[:edge-20,:,3]=0
blocked={}
protect_print(cover,corners,lines,np.zeros((4,2)),p,barcodes=blocked)
assert blocked['top']['extension_px']==0

# No reliable blank run or too much missing ink: retain the warning,
# without extending the jacket onto unverified scanner backing.
for missing in (None,round(1.5*p)):
    risky=cover.copy()
    risky[:edge,:,3]=255
    risky[:edge,:,:3]=255
    if missing is None:
        risky[:edge-p//2,:,:3]=(175,125,155)
        missing=p//2
    for i in range(30):
        x=edge+(i+18)*p
        risky[edge-missing:edge,x:x+p//4,:3]=20
    fields={}
    shifts=protect_print(risky,corners,lines,np.zeros((4,2)),p,barcodes=fields)
    assert np.all(shifts[0]==0) and fields['top']['extension_px']==0
    assert fields['top']['unresolved']
    out=Image.fromarray(risky[edge:,edge:edge+width])
    assert 'barcode' in barcode_checks(out,dict(vinyl_barcode_fields=fields),p,{})

image=np.full((1800,1800),248,np.uint8)
image[-15:-8,120:340:2]=0
def response(words):
    rows=['5\t1\t1\t1\t1\t1\t0\t0\t52\t23\t92\t'+word for word in words]
    return SimpleNamespace(returncode=0,stdout='\n'.join(rows).encode())
yes=response(['Photo','credits'])
no=response([])
with patch('shutil.which',return_value='ocr'),patch('subprocess.run') as proc:
    for t in range(4):
        proc.side_effect=[yes,no]
        assert margin_credit(np.rot90(image,t))==t*90
    proc.side_effect=[yes,yes]
    assert margin_credit(image) is None
    proc.side_effect=[response(['Photo']),no]
    assert margin_credit(image) is None
    proc.side_effect=[response(['Photo','PHOTO']),no]
    assert margin_credit(image) is None
    proc.reset_mock()
    assert margin_credit(image,deadline=0) is None and not proc.called
    light=image.copy()
    light[400:620,400:620]=145
    for t in range(4):
        proc.side_effect=[yes,no]
        assert booklet_direction(np.rot90(light,t))==t*90
    proc.side_effect=[yes,yes]
    assert booklet_direction(light) is None
print('print guard and sparse credits OK')

from scan_vinyl_jacket import exposed_corner
paper=np.full((15,100,3),245,np.uint8)
outside=np.full((8,100,3),(165,230,245),np.uint8)
assert exposed_corner(paper,outside,24)==0
paper[:,:12]=(175,220,245)
assert 12<=exposed_corner(paper,outside,24)<=15
assert exposed_corner(paper,outside[:,:,::-1],24)==0
paper[:]=245
paper[:,10:17]=(175,220,245)
assert exposed_corner(paper,outside,24)==0
