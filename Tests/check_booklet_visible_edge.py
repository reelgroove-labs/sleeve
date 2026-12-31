"""Measure after transparency, protect adjacent artwork and require the TIFF."""
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
from scan_leaf_transition import verify_short_spans, recheck_mask
from scan_vinyl_final import audit_export

PURPLE=(182,163,205)
YELLOW=(241,223,172)


def proof(path,source):
    return dict(part='insert',path=str(path),dpi=600,scans=[str(source)],verdict='GOOD',
                paper_border_audit={'status':'verified'},upright={'rotate_clockwise':0,'verdict':'GOOD'},
                booklet_source_frames={source.name:[[1,0,-80],[0,1,-80],[0,0,1]]})


def trial(base, colour, paper, turn, *, corner=False, ink=False, uncertain=False):
    page=base/'page.png'
    scan=base/'scan.tif'
    sheet=np.full((480,480,3),paper,np.uint8)
    width,depth=(6,6) if corner else (200,1)
    start=480-width if corner else 180
    sheet[:depth,start:start+width]=PURPLE if ink else colour
    sheet=np.rot90(sheet,turn)
    full=np.full((640,640,3),colour,np.uint8)
    full[80:560,80:560]=sheet
    Image.fromarray(full).save(scan)
    Image.fromarray(sheet).save(page)
    item=proof(page,scan)
    if uncertain: item['upright']['verdict']='DOUBT'
    before=page.read_bytes()
    warning=audit_export(item)
    if uncertain:
        assert warning and 'backing' in warning and page.read_bytes()==before
        return
    assert not warning,(warning,item)
    if ink:
        assert page.read_bytes()==before
    else:
        with Image.open(page) as im:
            pixels=np.asarray(im.convert('RGBA'))
        assert np.array_equal(pixels[:,:,:3],sheet)
        assert np.count_nonzero(pixels[:,:,3]<255)==width*depth
        assert np.all(np.rot90(pixels,-turn)[:depth,start:start+width,3]==0)
        clean=page.read_bytes()
        assert not audit_export(item) and page.read_bytes()==clean


def broken_transition(base):
    page,source=base/'page.png',base/'paper.tif'
    paper=np.full((640,640,3),PURPLE,np.uint8)
    paper[80:560,80:560]=245
    paper[80,100:114]=PURPLE
    paper[80,117:128]=PURPLE
    Image.fromarray(paper).save(source)
    Image.fromarray(paper[80:560,80:560]).save(page)
    before=page.read_bytes()
    assert not audit_export(proof(page,source)) and page.read_bytes()==before


def visible_strip(base,colour):
    ppm=24
    page=base/'visible.png'
    scan=base/'source.tif'
    item=proof(page,scan)
    review=dict(status='unmeasured',findings=[],unmeasured=[dict(side='top',span_px=[30,120])],
                repaired=[dict(side='top',kind='original booklet edge recovered')])
    full=np.full((480,480,3),colour,np.uint8)
    full[69:400,80:400]=245
    Image.fromarray(full).save(scan)
    pixels=np.full((320,320,4),245,np.uint8)
    pixels[:,:,3]=255
    def status():
        assert cv.imwrite(str(page),pixels)
        return verify_short_spans(page,[str(scan)],review,item['booklet_source_frames'],ppm)['status']
    assert status()=='verified'
    # Hidden RGB must be ignored, even when it would be a perfect match.
    pixels[:6,:,3]=0
    assert status()=='unmeasured'
    pixels[:6,:,:3]=0
    assert status()=='unmeasured'
    full[69:75,80:400]=colour
    Image.fromarray(full).save(scan)
    assert status()=='verified'
    pixels[:,55,3]=0
    assert status()=='unmeasured'
    pixels[:,55,3]=255
    item['booklet_source_frames'][scan.name][1][2]=-8
    assert status()=='unmeasured'
    scan.unlink()
    assert audit_export(item) and item['vinyl_export_check']['status']=='review'


def mixed_corner(base):
    # The scanner light can drift over a connected corner. A hard step to
    # similarly tinted printing must still stop the correction immediately.
    path=base/'page.png'
    scan=base/'corner.tif'
    outside=np.array([182,170,208])
    for ink in ([145,110,200],[220,208,246]):
        page=np.full((640,640,3),245,np.uint8)
        page[:8,24:]=24
        page[6:8,:24]=ink
        source=np.full((780,780,3),outside,np.uint8)
        source[70:710,70:710]=page
        for x in range(24):
            shift=(x%6)*4
            for y in range(-9,6):
                step=round(shift*min(1,(y+9)/8))
                source[70+y,70+x]=outside+[step,step,step//2]
        Image.fromarray(source).save(scan)
        page=source[70:710,70:710]
        Image.fromarray(page).save(path)
        item=proof(path,scan)
        item['booklet_source_frames'][scan.name]=[[1,0,-70],[0,1,-70],[0,0,1]]
        assert not audit_export(item)
        with Image.open(path) as output:
            result=np.asarray(output.convert('RGBA'))
        assert np.array_equal(result[:,:,:3],page)
        expected=np.full((640,640),255,np.uint8)
        expected[:6,:24]=0
        assert np.array_equal(result[:,:,3],expected),np.sum(result[:,:,3]!=expected)


def source_coverage(base):
    # The last TIFF can overlap only the background, or cover more exterior
    # than the TIFF whose visible paper line we are actually measuring.
    import scan_leaf_transition as check
    page=base/'visible.png'
    sources=[base/'one.tif',base/'two.tif']
    frames={p.name:np.eye(3).tolist() for p in sources}
    pixels=np.full((300,300,4),255,np.uint8)
    pixels[:3,:,3]=0
    for p in sources:
        Image.fromarray(pixels[:,:,:3]).save(p)
    review=dict(status='conflict',findings=[dict(side='top',span_px=[40,110],kind='missing_paper')],
                repaired=[dict(side='top',kind='original booklet edge recovered')])
    band=np.full((86,70,3),255,np.uint8)
    good=np.ones((86,70),bool)
    outside_only=good.copy()
    outside_only[60:]=False
    short=good.copy()
    short[:8]=False
    def trial(samples):
        with patch.object(check,'aligned_band',side_effect=[(band,mask) for mask in samples]), \
             patch.object(check,'transition',side_effect=lambda b,z,*a: None if z==60 else ('test',np.array([0]))), \
             patch.object(check,'recheck_mask',return_value={'status':'remeasure'}):
            return check.measure_spans(page,sources,review,frames,20,allow_recovery=True,image=pixels)['status']
    assert trial([good,outside_only])==trial([outside_only,good])=='remeasure'
    assert trial([short,good])==trial([good,short])=='conflict'


def remeasured_page(base):
    path=base/'page.png'
    before=np.full((640,800,4),255,np.uint8)
    before[40:300,-1,3]=0
    assert cv.imwrite(str(path),before)
    fixed=np.full_like(before,255)
    frames={'scan.tif':np.eye(3).tolist()}
    review={'status':'conflict','repaired':[{'side':'right','pixels':6}]}
    passed={'status':'verified','findings':[],'unmeasured':[]}
    with patch('scan_booklet_mask.recover_mask',return_value=fixed), \
         patch('scan_leaf_transition.measure_spans',side_effect=[passed,review,passed,passed]), \
         patch('scan_vinyl_booklet.audit_booklet_recovery',return_value=(passed,{},{})):
        # No writes if the pending span passes but the full check does not.
        assert recheck_mask(path,before,[],review,frames,'right',20) is review
        assert np.array_equal(cv.imread(str(path),-1),before)
        checked=recheck_mask(path,before,[],review,frames,'right',20)
        assert np.array_equal(cv.imread(str(path),-1),fixed)
        assert checked['repaired'][-1]['area_px']==260
        assert checked['size_mm']==[40.,32.]
        assert checked['side_lengths']==dict(top=800,bottom=800,left=640,right=640)
        assert checked['booklet_source_frames']==frames


with tempfile.TemporaryDirectory() as folder:
    base=Path(folder)
    for turn in range(4):
        for colour in (YELLOW,PURPLE):
            trial(base,colour,245,turn)
            trial(base,colour,47,turn,corner=True)
    trial(base,YELLOW,245,0,ink=True)
    trial(base,PURPLE,245,0,uncertain=True)
    remeasured_page(base)
    source_coverage(base)
    mixed_corner(base)
    broken_transition(base)
    visible_strip(base,PURPLE)
    visible_strip(base,YELLOW)
print('PASS: visible booklet edge, incomplete coverage, saved mask, yellow, violet, dark stock and printed colour')
