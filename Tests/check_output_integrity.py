"""Final checks for partial imports, failed naming, broken pixels and uncut CD centres."""
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'))
import studio_bridge as bridge

events=[]
with tempfile.TemporaryDirectory() as temp, patch.object(bridge,'emit',side_effect=lambda event,**kw:events.append((event,kw))):
    root=Path(temp)
    def audit(file, action='audit'):
        events.clear()
        bridge.audit_files(dict(discogs='123',useNames=True),[file],action)
        return next(v['audits'][0] for k,v in events if k=='audit')

    for ext in ['tif','jpg','png']:
        f=root/('back.'+ext)
        Image.new('RGB',(800,800),'red').save(f)
        row=dict(path=str(f),part='back')
        assert audit(row)['readable']
        f.write_bytes(f.read_bytes()[:f.stat().st_size//2])
        try:
            audit(row)
        except ValueError:
            assert any(k=='audit' and not v['audits'][0]['readable'] for k,v in events)
        else:
            raise AssertionError('Truncated file passed: '+ext)

    f=root/'disc.png'
    for radius in (0,1,37,78):
        im=Image.new('RGBA',(600,600))
        draw=ImageDraw.Draw(im)
        draw.ellipse((2,2,598,598),fill='red')
        if radius:draw.ellipse((300-radius,300-radius,300+radius,300+radius),fill=(0,0,0,0))
        im.save(f)
        for part in ('cd','cd1','cd2'):
            row=dict(path=str(f),part=part,verdict='GOOD',why=[])
            bridge.verify_source_result(row,'cd')
            result=audit(row)
            assert result['round'] and result['centreOpen']==(radius>=37)
            assert row['verdict']==('GOOD' if radius>=37 else 'DOUBT')
        assert 'centreOpen' not in audit(dict(path=str(f),part='sidea'))
    draw.line((300,300,599,300),fill=(0,0,0,0),width=8)
    im.save(f)
    assert not audit(dict(path=str(f),part='cd'))['centreOpen']

    for named in [True,False]:
        record=dict(path=str(f),part='front',scans=['01.tif'],verdict='GOOD')
        if named:record['namesApplied']=True
        else:record['name_note']='offline'
        assert audit(bridge.facts_file(record),'scan')['namesApplied']==named
        assert any(k=='warning' for k,v in events)!=named

    req=dict(format='cd',output=temp)
    rows=[dict(path=str(f),part='front',group='1'),dict(path=str(root/'back.tif'),part='back',group='')]
    with patch.object(bridge,'facts_scan') as worker, patch.object(bridge,'remember_layout') as remember:
        try:
            bridge.scan(req,rows,root)
        except ValueError as exc:
            assert 'back.tif' in str(exc)
        else:
            raise AssertionError('An unassigned scan disappeared')
        worker.assert_not_called()
        remember.assert_not_called()
        rows[1]['reference']=True
        bridge.scan(req,rows,root)
        worker.assert_called_once()
print('Output integrity checks passed.')
