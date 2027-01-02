"""Integration boundaries for automatic single and maxi checks."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import tempfile

root=Path(__file__).resolve().parents[1]/'Resources'
sys.path[:0]=[str(root),str(root/'Tools')]
import studio_bridge as bridge
import scan_paper_border_review as edges
import scan_paper_text as text
import scan_disc_chroma_boundary as disc
import scan_maxi_final as maxi

def item(part='front'):
    return dict(part=part,verdict='GOOD',dpi=600,path='output.png',scans=['raw.tif'],why=[],choices=[])

with patch.object(bridge,'emit'), tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    for fmt in ('cd-maxi','cd-cardsleeve'):
        (folder/'Studio-processing.json').write_text(json.dumps(dict(route='facts',format=fmt,release_dpi=600)))
        req=dict(earlier=[str(folder/'front.png')],format='auto',packaging='auto',rerunPart='front')
        with patch.object(bridge,'job_folder',return_value=folder), patch.object(bridge,'facts_part',return_value=item()) as made, patch.object(bridge,'verify_source_result') as checked:
            bridge.scan(req,[dict(path='raw.tif',part='front')],folder)
            assert made.call_args.args[6:8]==(fmt,600)
            assert checked.call_args.args[1]==fmt
        assert bridge.earlier_facts(dict(req,packaging='digipak'))[0]['packaging']=='digipak'
    with patch.object(edges,'verify_and_repair',return_value=dict(status='verified')), patch.object(bridge,'check_maxi_outline_if_missing'):
        for fmt in ('cd','cd-slimjewel','cd-digipak','cd-cardsleeve','cd-maxi'):
            result=item()
            timeout=dict(status='unmeasured',findings=[],recognized_export_regions=0,unread_rotations=4)
            with patch.object(text,'verify_text_margin',return_value=timeout):
                bridge.verify_source_result(result,fmt)
            assert result['verdict']=='DOUBT' and 'Printed margin check incomplete' in result['why'][0]
        for margin,expected in [(OSError('reader failed'),'DOUBT'),
            (dict(status='checked',findings=[],unread_rotations=1),'DOUBT'),
            (dict(status='unmeasured',findings=[],recognized_export_regions=0,unread_rotations=0),'GOOD')]:
            result=item()
            with patch.object(text,'verify_text_margin',side_effect=[margin]):
                bridge.verify_source_result(result,'cd-maxi')
            assert result['verdict']==expected and bool(result['why'])==(expected=='DOUBT')
    from PIL import Image, ImageDraw
    sample = Image.new('RGBA',(1200,1200))
    draw = ImageDraw.Draw(sample)
    draw.ellipse((4,4,1195,1195),fill='white')
    draw.ellipse((525,525,675,675),fill=(0,0,0,0))
    sample.save(folder/'cd.png')
    missing = dict(item('cd'),path=str(folder/'missing.png'))
    with patch.object(disc,'repair_printed_disc',return_value=None):
        bridge.verify_source_result(missing,'cd-cardsleeve')
        assert missing['verdict']=='DOUBT' and any('centre' in why for why in missing['why'])
    for response,expected in [(OSError('read failed'),'DOUBT'),(None,'GOOD')]:
        result=dict(item('cd'),path=str(folder/'cd.png'))
        with patch.object(disc,'repair_printed_disc',side_effect=[response]):
            bridge.verify_source_result(result,'cd-cardsleeve')
        assert result['verdict']==expected
    for status in ('verified','contradicted','unmeasured'):
        result=dict(item(),maxi_final_edge_audit=dict(status='verified'))
        def repair(row,**kwargs):
            row['paper_border_audit']=dict(status='verified',repaired=[dict(side='right')])
        with patch.object(bridge,'verify_paper_file',side_effect=repair), patch.object(maxi,'audit_saved_cut',return_value=dict(status=status)) as check:
            bridge.verify_source_result(result,'cd-maxi')
            check.assert_called_once_with('output.png',['raw.tif'],600)
            assert result['maxi_final_edge_audit']['status']==status
            assert result['verdict']==('GOOD' if status=='verified' else 'DOUBT')
    with patch.object(edges,'verify_and_repair',return_value=dict(status='verified',source_samples={'top':100})):
        assert maxi.audit_saved_cut('missing.png',[],600)['status']=='unmeasured'
    image_path = folder/'rectangular.png'
    Image.new('RGB',(100,100)).save(image_path)
    for coverage,span,expected in [(1.,[3,997],'verified'),(.8,[3,997],'unmeasured'),
                                   (1.,[120,997],'unmeasured')]:
        report=dict(status='verified',source_samples=dict(top=70,bottom=70,left=70,right=0),
                    side_lengths=dict(right=1000),
                    confirmed_sections=[dict(side='right',span_px=span,coverage=coverage)])
        with patch.object(edges,'verify_and_repair',return_value=report):
            assert maxi.audit_saved_cut(image_path,[],600)['status']==expected
print('Single and maxi rerun, incomplete checks, final saved outline and missing coverage passed.')

# Even a later shadow-only rewrite without a repaired list invalidates the first measurements.
from contextlib import ExitStack
import scan_card_shadow_edge as shadow
import scan_card_print_recovery as recovery
import scan_paper_face_confirmation as face
import scan_card_print_band as band

with tempfile.TemporaryDirectory() as tmp, patch.object(bridge,'emit'):
    path=Path(tmp)/'back.png'
    valid=dict(status='checked',findings=[],recognized_export_regions=2,unread_rotations=0)
    clipped=dict(status='doubt',findings=[dict(kind='possible_clipped_print',side='bottom',
                                              span_px=[25,80],gap_mm=0)])
    for side,letters in [(s,valid) for s in ('left','right','bottom','top')]+[
            (None,clipped),(None,OSError('text failed')),(None,valid)]:
        Image.new('RGB',(140,140)).save(path)
        row=dict(item('back'),path=str(path))
        def trim(p,scans,dpi,audit,**kwargs):
            temp=p.with_name('temp.png')
            Image.new('RGB',(140,140),'white').save(temp)
            temp.replace(p)
            return audit
        fresh=dict(status='verified',side_lengths=dict.fromkeys(('top','bottom','left','right'),140))
        if side:
            fresh.update(status='conflict',findings=[dict(side=side,kind='missing_paper',span_px=[20,90])])
        with ExitStack() as stack:
            for module,name in [(recovery,'repair_verified_back_margin'),(recovery,'trim_layered_card_lip'),
                                (edges,'repair_confirmed_card_step'),(face,'confirm_reported_paper_edges'),
                                (band,'check_remaining')]:
                stack.enter_context(patch.object(module,name,side_effect=lambda *a,**kw:a[3]))
            stack.enter_context(patch.object(shadow,'trim_card_shadow',side_effect=trim))
            borders=stack.enter_context(patch.object(edges,'verify_and_repair',side_effect=[dict(status='verified'),fresh]))
            captions=stack.enter_context(patch.object(text,'verify_text_margin',side_effect=[valid,letters]))
            bridge.verify_source_result(row,'cd-cardsleeve')
            for check in (borders,captions):
                assert check.call_count==2 and check.call_args.kwargs['allow_repair'] is False
                assert not check.call_args.kwargs['excluded']
            assert row['paper_border_audit']['saved_png_recheck']
            assert row['verdict']==('GOOD' if not side and letters is valid else 'DOUBT'),row
print('Replaced PNG checked on all sides and for clipped text, including failed OCR.')

# A local pale arc trim can make the saved mask fail the strict roundness
# check before the comparison to the TIFF even starts. Never accept that
# rough estimate as the final circle. No release metadata is needed.
import numpy as np
import cv2 as cv
offsets=np.linspace(-1,1,9)
rays=np.array([255,255,255,180,120,40,0,0,0],np.uint8)[:,None]
np.testing.assert_allclose(disc.rim_offsets(rays,offsets),[-.03125])
for index,value in [(0,0),(6,255),(-1,255)]:
    damaged=rays.copy()
    damaged[index]=value
    assert disc.rim_offsets(damaged,offsets) is None
with patch.object(bridge,'emit'), tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'disc.png'
    src=Path(tmp)/'source.tif'
    dpi=300
    n=1400
    centre=(710,700)
    original=np.full((n,n,3),205,np.uint8)
    cv.circle(original,centre,685,(180,110,30),-1,cv.LINE_AA)
    cv.line(original,(27,700),(1393,700),(238,238,238),27)
    cv.putText(original,'TRACK 1',(865,615),cv.FONT_HERSHEY_SIMPLEX,2,(245,242,245),4)
    assert cv.imwrite(str(src),original)
    test=cv.cvtColor(original,cv.COLOR_BGR2BGRA)
    alpha=np.zeros((n,n),np.uint8)
    cv.circle(alpha,(700,700),691,255,-1,cv.LINE_AA)
    cv.circle(alpha,centre,90,0,-1,cv.LINE_AA)
    # Opposite short trims leave enough of the initial outline to recover it.
    yy,xx=np.ogrid[:n,:n]
    radius=np.hypot(xx-700,yy-700)
    alpha[(radius>686)&(abs(xx-700)<320)]=0
    test[:,:,3]=alpha
    test[alpha==0,:3]=0
    assert disc.output_disc_circle(test,dpi) is None
    assert cv.imwrite(str(path),test)
    before=path.read_bytes()
    def review():
        row=dict(item('cd'),path=str(path),dpi=dpi,scans=[str(src)],light_outer_rim_trimmed_px=5)
        bridge.verify_source_result(row,'cd-cardsleeve')
        return row
    with patch.object(disc,'register_paper',return_value=None):
        failed=review()
        assert failed['verdict']=='DOUBT' and failed['printed_rim_audit']['status']=='unmeasured'
        assert path.read_bytes()==before
    # A missing angular sector cannot be hidden by high global coverage.
    angles=np.arange(720)*2*np.pi/720
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    obscured=original.copy()
    cv.ellipse(obscured,centre,(697,697),0,36,49,(190,190,190),-1)
    assert disc.ink_profile(obscured,np.eye(3),np.r_[centre,685],dpi/25.4,unit) is None
    with patch.object(disc,'register_paper',return_value=np.eye(3)):
        with patch.object(disc,'render',return_value=test):
            assert review()['verdict']=='DOUBT' and path.read_bytes()==before
        # A round result can still be the wrong size. Check the actual
        # antialiased edge, not the radius of the last opaque pixel centres.
        real_render=disc.render
        def wrong_radius(image,raw,transform,fit,ppm,profile):
            candidate=real_render(image,raw,transform,fit,ppm,profile)
            origin,_=disc.render_bounds(fit,ppm,profile)
            cx,cy=fit[:2]-origin
            y,x=np.ogrid[:candidate.shape[0],:candidate.shape[1]]
            dist=np.hypot(x-cx,y-cy)
            rim=dist>fit[2]-3
            candidate[:,:,3][rim]=np.rint(255*np.clip(fit[2]+error+.5-dist[rim],0,1))
            return candidate
        for error in (-1.25,1.25):
            with patch.object(disc,'render',side_effect=wrong_radius):
                rejected=review()
                assert rejected['verdict']=='DOUBT' and path.read_bytes()==before
                assert 'radius' in rejected['printed_rim_audit']['reason'],rejected
        corrected=review()
        assert corrected['verdict']=='GOOD',corrected
        assert corrected['printed_rim_audit']['radius_error_px']<.09*dpi/25.4
        assert corrected['printed_rim_audit']['profile_samples']>600
        fixed=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        cx,cy,r=disc.output_disc_circle(fixed,dpi)
        assert abs(r-685)<1.5
        ox,oy=centre-np.rint([cx,cy]).astype(int)
        assert np.array_equal(fixed[400-oy:1000-oy,400-ox:1100-ox],test[400:1000,400:1100])
        assert fixed[658-oy,1392-ox,3]==255 and test[658,1392,3]==0
        assert np.array_equal(fixed[658-oy,1392-ox,:3],original[658,1392])
        assert test[658,18,3]==255 and (18<ox or fixed[658-oy,18-ox,3]==0)
        stable=path.read_bytes()
        assert review()['verdict']=='GOOD' and path.read_bytes()==stable

        # A shorter, shallower local trim still passes the global circle
        # test. It needs the same source profile, not a plain circular cut.
        short=cv.cvtColor(original,cv.COLOR_BGR2BGRA)
        mask=np.zeros((n,n),np.uint8)
        cv.circle(mask,(700,700),691,255,-1,cv.LINE_AA)
        cv.circle(mask,centre,90,0,-1,cv.LINE_AA)
        mask[(radius>689)&(abs(xx-700)<100)]=0
        short[:,:,3]=mask
        short[mask==0,:3]=0
        assert disc.output_disc_circle(short,dpi) is not None
        assert cv.imwrite(str(path),short)
        initial=path.read_bytes()
        with patch.object(disc,'ink_profile',return_value=None):
            unconfirmed=review()
            assert unconfirmed['verdict']=='DOUBT' and path.read_bytes()==initial
        short_result=review()
        assert short_result['verdict']=='GOOD',short_result
        assert short_result['printed_rim_audit']['profile_samples']>600
        # The two original trims left different RGB behind full transparency.
        other=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        assert np.array_equal(other[:,:,3],fixed[:,:,3])
        visible=fixed[:,:,3]>0
        assert np.array_equal(other[visible],fixed[visible])
        stable=path.read_bytes()
        assert review()['verdict']=='GOOD' and path.read_bytes()==stable
print('Trimmed colour disc: source recovery, opening and text, rejection and repeat checks passed.')
