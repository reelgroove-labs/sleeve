"""A source-measured curl must restore print without notches or invented pixels."""
from pathlib import Path
import copy
import json
import sys
import tempfile
from unittest.mock import patch
import cv2 as cv
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'/'Tools'))
import scan_booklet_rectify as rectify
import scan_booklet_export as export
import scan_vinyl_booklet as booklet

cv.setNumThreads(1)
ppm=600/25.4
with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    rng=np.random.default_rng(42)
    raw=np.empty((2400,2400,3),np.uint8);raw[:]=(205,160,185)
    texture=rng.integers(-22,23,(2400,2400,1),dtype=np.int16)
    paper=np.uint8(np.clip(np.array([140,205,225])+texture,0,255))
    xx,yy=np.meshgrid(np.arange(2400),np.arange(2400))
    extra=4+18*(.5+.5*np.cos((xx-100)*2*np.pi/2200))
    mask=(xx>=96)&(xx<2304)&(yy>=96)&(yy<=2299+extra)
    raw[mask]=paper[mask]
    for y in range(160,2200,110):
        cv.putText(raw,f'Original source print {y}',(170,y),cv.FONT_HERSHEY_SIMPLEX,1.3,(40,45,50),2)
    # Put ink in the missing strip, not merely a blank extendable margin.
    ink=raw[2297:2317,100:650]
    ink[mask[2297:2317,100:650],:2]=(50,100)
    left,right=root/'left.tif',root/'right.tif'
    cv.imwrite(str(left),raw[:,:1550]);cv.imwrite(str(right),raw[:,950:])
    scans=list(map(str,(left,right)))
    frames={left.name:[[1.,0.,-100.],[0.,1.,-100.],[0.,0.,1.]],
            right.name:[[1.,0.,850.],[0.,1.,-100.],[0.,0.,1.]]}
    image=raw[100:2300,100:2300].copy()
    output=root/'page.png';Image.fromarray(cv.cvtColor(image,cv.COLOR_BGR2RGB)).save(output,dpi=(600,600))
    atlas=root/'atlas.png';cv.imwrite(str(atlas),cv.cvtColor(raw,cv.COLOR_BGR2BGRA))
    stitch=dict(path=str(atlas),frame=[[1.,0.,-100.],[0.,1.,-100.],[0.,0.,1.]])
    audit=dict(status='conflict',findings=[dict(side='bottom',kind='missing_paper',depth_mm=.9)],unmeasured=[])
    before=output.read_bytes()
    for invalid in (dict(status='verified'),dict(audit,unmeasured=[dict(side='left')]),
                    dict(audit,findings=[dict(side='bottom',kind='retained_backing')])):
        assert rectify.recover_curved_margin(output,scans,ppm,invalid,frames,stitch) is invalid
        assert output.read_bytes()==before
    result=rectify.recover_curved_margin(output,scans,ppm,audit,frames,stitch)
    assert result['status']=='verified',result
    model=json.loads(json.dumps(result['rectification']))
    saved=cv.imread(str(output));assert saved.shape[0]>image.shape[0]
    assert all(v['confirmed_px']==v['length_px'] for v in result['perimeter'].values())
    assert result['repaired'][-1]['maximum_source_recovery_px']>15
    with Image.open(output) as png:
        assert abs(png.info['dpi'][0]-600)<.1
        assert 'A' not in png.getbands() # all four edges are straight and fully opaque
    # Every old vertical interval is contained in the monotone source map.
    for turn,side in enumerate(rectify.SIDES):
        m=copy.deepcopy(model)
        if turn%2:
            m.update(original_size=model['original_size'][::-1],output_size=model['output_size'][::-1])
        m['side']=side
        assert rectify.validate_model(m,(m['output_size'][1],m['output_size'][0],3),ppm)
        x,y=np.meshgrid(np.arange(m['output_size'][0],dtype=np.float32)[::100],
                        np.arange(m['output_size'][1],dtype=np.float32)[::100])
        sx,sy=rectify.source_points(x,y,m);assert np.isfinite(sx).all() and np.isfinite(sy).all()
        inverse=rectify.unwarp(np.zeros((m['output_size'][1],m['output_size'][0],3),np.uint8),m)
        assert inverse.shape[:2]==(m['original_size'][1],m['original_size'][0])
    assert rectify.verify_rectified_booklet(output,scans,model,ppm)['status']=='verified'
    for missing in ([],scans[:1],[str(root/'absent.tif'),scans[1]],scans+scans[:1]):
        assert rectify.verify_rectified_booklet(output,missing,model,ppm)['status']!='verified'
    invalid=copy.deepcopy(model);invalid['extent'][5]=1000
    assert rectify.verify_rectified_booklet(output,scans,invalid,ppm)['status']!='verified'
    original=output.read_bytes();saved[10,10]^=255;cv.imwrite(str(output),saved)
    assert rectify.verify_rectified_booklet(output,scans,model,ppm)['status']!='verified'
    # Even updating a PNG hash cannot make erased, high-contrast source print pass.
    output.write_bytes(original);saved=cv.imread(str(output));saved[:20,70:300]=255;cv.imwrite(str(output),saved)
    altered=copy.deepcopy(model);altered['pixel_hash']=rectify.pixel_hash(saved)
    assert rectify.verify_rectified_booklet(output,scans,altered,ppm)['status']!='verified'
    output.write_bytes(original)
    rgba=cv.cvtColor(cv.imread(str(output)),cv.COLOR_BGR2BGRA);rgba[0,30,3]=0;cv.imwrite(str(output),rgba)
    assert rectify.verify_rectified_booklet(output,scans,model,ppm)['status']!='verified'
    output.write_bytes(original)
    # A resumed result must retain its nonlinear source map and never use
    # the flat-crop repair path or change any bytes.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'))
    import studio_bridge as bridge
    resumed=dict(path=str(output),part='insert',dpi=600,scans=scans,verdict='GOOD',why=[],
                 paper_border_audit=json.loads(json.dumps(result)),booklet_source_frames=frames)
    with patch.object(bridge,'emit'), patch('scan_paper_border_review.verify_and_repair',side_effect=AssertionError('stale homography')):
        bridge.verify_paper_file(resumed,paper_format='vinyl',check_text=False)
    assert resumed['verdict']=='GOOD' and resumed['paper_border_audit']['status']=='verified'
    assert output.read_bytes()==original
    with Image.open(output) as png:
        warning,change=export.inspect(png,resumed,ppm,{})
    assert warning is None and change is None
    left.write_bytes(b'Not a TIFF')
    assert rectify.verify_rectified_booklet(output,scans,model,ppm)['status']!='verified'
    assert output.read_bytes()==original

    # Curvature of a paper silhouette does not prove that the print bends
    # with it. Also examine the discarded strip and the three other sides.
    for defect in ('straight rule', 'purple corner', 'thin stroke'):
        probe = raw.copy()
        if defect == 'straight rule':
            probe[2200:2203,100:2300] = 0
        elif defect == 'purple corner':
            probe[96:108,96:126] = (205,160,185)
        else:
            assert mask[2318:2320,2110:2250].all()
            probe[2318:2320,2110:2250] = (0,0,254)
        assert cv.imwrite(str(left),probe[:,:1550]) and cv.imwrite(str(right),probe[:,950:])
        assert cv.imwrite(str(atlas),cv.cvtColor(probe,cv.COLOR_BGR2BGRA))
        assert cv.imwrite(str(output),probe[100:2300,100:2300])
        untouched = output.read_bytes()
        rejected = rectify.recover_curved_margin(output,scans,ppm,audit,frames,stitch)
        assert rejected['status']=='conflict' and output.read_bytes()==untouched, defect

# The approved-page path must not enter the new recovery, even with a stitch.
okay=dict(status='verified',findings=[],unmeasured=[])
with patch.object(booklet,'_verify_booklet_gaps',return_value=okay), \
     patch.object(booklet,'finish_straight_margin',return_value=okay), \
     patch.object(rectify,'recover_curved_margin') as repair:
    assert booklet.verify_booklet_gaps('unchanged',[],600,okay,source_frames={'a':np.eye(3)},stitch={'path':'unused'}) is okay
    repair.assert_not_called()
print('booklet rectification: source recovery, straight edges, missing/corrupt sources, content loss and GOOD no-op passed')
