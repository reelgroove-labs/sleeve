"""Saved-file checks, including a rejected repair and safe retries."""
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
from scan_vinyl_final import audit_export
from scan_sticker import round_rect_mask

with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'result.png'
    raw=Path(td)/'source.tif'
    item=dict(path=str(path),part='labela',dpi=254,verdict='GOOD',scans=[str(raw)],
              vinyl_label_spindle=dict(diameter_mm=7.5))
    im=Image.new('RGBA',(1000,1000))
    draw=ImageDraw.Draw(im)
    draw.ellipse((0,0,999,999),fill='black')
    draw.ellipse((463,463,537,537),fill=(0,0,0,0))
    im.save(path)
    original=path.read_bytes()
    assert audit_export(item) is None and path.read_bytes()==original
    for damage in [(450,0,550,70),(0,0,999,50)]:
        broken=im.copy()
        ImageDraw.Draw(broken).rectangle(damage,fill=(0,0,0,0))
        broken.save(path)
        bad=path.read_bytes()
        assert audit_export(item) and path.read_bytes()==bad
    shifted=Image.new('RGBA',(1000,1000))
    mask=ImageDraw.Draw(shifted)
    mask.ellipse((0,2,991,995),fill='red')
    mask.ellipse((463,463,537,537),fill=(0,0,0,0))
    shifted.save(path)
    assert audit_export(dict(item,source_label_ellipse=[0,0,994,991,90])) is None
    assert audit_export(dict(item,source_label_ellipse=[0,0,1011,1014,90],diameter_mm=99.25)) is None
    assert audit_export(dict(item,source_label_ellipse=[0,0,994,991,90],diameter_mm=101.25))
    assert audit_export(dict(item,source_label_ellipse=[0,0,995,1015,90]))
    im.save(path)
    im.putpixel((500,500),(0,0,0,255))
    im.save(path)
    damaged=path.read_bytes()
    with patch('scan_paper_border_review.save',return_value=None):
        assert audit_export(item) and path.read_bytes()==damaged
        assert 'repair_rejected' in item['vinyl_export_check']
        assert 'repair' not in item['vinyl_export_check']
    def reject_candidate(image,part,ppm,audit):
        if image.getpixel((500,500))[3]:
            audit['original_only']=True
            return 'Original is closed.'
        audit['candidate_only']=True
        return 'Trial is unsafe.'
    with patch('scan_vinyl_final.circle_checks',side_effect=reject_candidate):
        assert audit_export(item)=='Original is closed.' and path.read_bytes()==damaged
        report=item['vinyl_export_check']
        assert report['original_only'] and 'candidate_only' not in report
        assert report['repair_rejected']=='Trial is unsafe.'
    assert audit_export(item) is None and item['vinyl_export_check']['repair']
    assert Image.open(path).getpixel((500,500))[3]==0
    repaired=path.read_bytes()
    assert audit_export(item) is None and path.read_bytes()==repaired
    im.save(path)
    assert audit_export(dict(item,decision={'crop':'keep'})) is None and path.read_bytes()==damaged
    assert audit_export(dict(item,vinyl_label_spindle={})) and path.read_bytes()==damaged
    draw.rectangle((490,455,510,475),fill='black')
    im.save(path)
    assert audit_export(item)
    record=Image.new('RGBA',(1000,1000))
    d=ImageDraw.Draw(record)
    d.ellipse((0,0,999,999),fill='black')
    d.ellipse((463,463,537,537),fill=(0,0,0,0))
    record.save(path)
    assert audit_export(dict(item,part='sidea')) is None
    d.rectangle((480,0,520,12),fill=(0,0,0,0))
    record.save(path)
    assert 'outside edge' in audit_export(dict(item,part='sidea'))
    paper=Image.new('RGB',(800,800),'white')
    ImageDraw.Draw(paper).rectangle((42,0,110,2),fill=(170,155,185))
    paper.save(path)
    Image.new('RGB',(800,800),(170,155,185)).save(raw)
    assert 'backing' in audit_export(dict(item,part='front'))
    Image.new('RGB',(800,800),'white').save(raw)
    assert audit_export(dict(item,part='front')) is None
    assert audit_export(dict(item,part='insert',upright={'verdict':'DOUBT'}))
    assert audit_export(dict(item,part='insert',paper_border_audit={'status':'conflict'}))
    mask=round_rect_mask(750,360,45)
    rgb=np.full((*mask.shape,3),45,'uint8')
    rgb[mask==0]=235
    rgb[:2,330:610]=235
    Image.fromarray(np.dstack((rgb,mask))).save(path)
    before=path.read_bytes()
    sticker=dict(item,part='sticker',shape='rectangle',dpi=600)
    assert audit_export(sticker) and path.read_bytes()==before
    rgb[:2,:]=235
    Image.fromarray(np.dstack((rgb,mask))).save(path)
    assert audit_export(sticker) is None and sticker["vinyl_export_check"].get("repair")
    assert np.array_equal(np.array(Image.open(path))[3:-3],np.dstack((rgb,mask))[3:-3])
    Image.new('RGBA',(600,600)).save(path)
    assert audit_export(sticker)

# A biased, short arc in a translucent opening must not override a full
# measured lip. Reject unsupported extrapolation from a partial edge.
from scan_facts_route import registered_outer_lip
import cv2 as cv
sample=np.full((300,300,3),235,np.uint8)
cv.circle(sample,(148,154),91,(77,77,77),-1)
cv.circle(sample,(148,154),85,(215,215,215),-1)
trial=(150,150,81,.80)
lip=registered_outer_lip(sample,trial,24)
assert lip and np.max(np.abs(np.array(lip[:3])-[148,154,91]))<1
assert registered_outer_lip(sample,lip,24) is None
sample[:145]=235
assert registered_outer_lip(sample,trial,24) is None

# Booklet corner with purple backing directly connected to the outside.
# Preserve the adjoining print, all colour channels, and resist a second cut.
with tempfile.TemporaryDirectory() as td:
    raw=Path(td)/'book.tif'
    path=Path(td)/'page.png'
    paper=np.full((640,640,3),245,np.uint8)
    paper[:8,:18]=[185,175,208]
    paper[:8,18:]=25
    full=np.full((740,740,3),[180,169,201],np.uint8)
    full[50:690,50:690]=paper
    Image.fromarray(full).save(raw)
    Image.fromarray(paper).save(path)
    item=dict(path=str(path),part='insert',dpi=600,verdict='GOOD',scans=[str(raw)],
              booklet_source_frames={raw.name:[[1,0,-50],[0,1,-50],[0,0,1]]})
    before=path.read_bytes()
    # A registered tile alone does not establish reading direction or crop.
    assert audit_export(item) and path.read_bytes()==before
    item['upright']={'verdict':'GOOD','rotate_clockwise':0}
    assert audit_export(item) and path.read_bytes()==before
    item['paper_border_audit']={'status':'verified'}
    assert audit_export(item) is None
    assert item['vinyl_export_check']['repair'] and 'corner_cast' not in item['vinyl_export_check']
    with Image.open(path) as im:
        pixels=np.asarray(im.convert('RGBA'))
        assert np.array_equal(pixels[:,:,:3],paper)
        assert np.sum(pixels[:,:,3]<255)==144 and pixels[0,18,3]==255
    before=path.read_bytes()
    assert not audit_export(item) and path.read_bytes()==before

    # Equal basenames in separate folders use the stitcher's disambiguated
    # paths. The two TIFFs must never borrow each other's transformation.
    duplicate=raw.parent/'other'/raw.name
    duplicate.parent.mkdir()
    Image.fromarray(full).save(duplicate)
    Image.fromarray(paper).save(path)
    item.update(scans=[str(raw),str(duplicate)],
                booklet_source_frames={str(raw):item['booklet_source_frames'][raw.name]})
    with patch('scan_vinyl_final.confirmed_corners',return_value=None):
        assert audit_export(item) is None and item['vinyl_export_check'].get('repair')
    with Image.open(path) as im:
        assert np.array_equal(np.asarray(im.convert('RGBA')),pixels)

    # Purple ink abutting a thin band of purple backing is still artwork.
    # Only the two rows matching the exterior may become transparent.
    paper[:2,:24]=[185,175,208]
    paper[2:8,:24]=[145,110,200]
    full[50:690,50:690]=paper
    Image.fromarray(full).save(raw)
    Image.fromarray(paper).save(path)
    item.update(scans=[str(raw)],booklet_source_frames={raw.name:item['booklet_source_frames'][str(raw)]})
    assert audit_export(item) is None
    expected=np.full(paper.shape[:2],255,np.uint8)
    expected[:2,:24]=0
    with Image.open(path) as im:
        actual=np.asarray(im.convert('RGBA'))
        assert np.array_equal(actual[:,:,:3],paper)
        assert np.array_equal(actual[:,:,3],expected), int((actual[:,:,3]==0).sum())
    before=path.read_bytes()
    assert not audit_export(item) and path.read_bytes()==before

    # A decision on orientation is not a waiver of the final review.
    Image.fromarray(paper).save(path)
    before=path.read_bytes()
    assert audit_export(dict(item,decision={'rotate':90})) and path.read_bytes()==before

print('PASS: opening, edge, approval, sticker, orientation, evidence, retries, rollback and purple print')
