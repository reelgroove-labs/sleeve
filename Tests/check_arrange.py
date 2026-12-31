"""Slots from the arrange screen: the user's grouping is followed exactly and remembered per folder."""
from pathlib import Path
import sys,json,tempfile
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'Resources'));sys.path.insert(0,str(root/'Resources/Tools'))
import studio_bridge as B
with tempfile.TemporaryDirectory() as folder:
    folder=Path(folder)
    rows=[{'path':str(folder/f'Scan {i}.jpeg'),'part':part,'group':group,'reference':False} for i,part,group in
          [(1,'sidea','a'),(2,'sidea','a'),(3,'sideb','b'),(4,'sideb','b'),(5,'unknown','x'),(6,'unknown','x'),(7,'front','')]]
    rows.append({'path':str(folder/'Scan 8.jpeg'),'part':'unknown','group':'a','reference':True})
    layout=B.layout_from_groups(rows)
    remembered=[{'part':'sidea','files':['Scan 1.jpeg','Scan 2.jpeg']},{'part':'sideb','files':['Scan 3.jpeg','Scan 4.jpeg']},{'part':'','files':['Scan 5.jpeg','Scan 6.jpeg']}]
    assert layout==[dict(group,files=[str(folder/name) for name in group['files']]) for group in remembered],layout
    mixed=[dict(rows[0]),dict(rows[1],part='sideb')]
    assert B.layout_from_groups(mixed)==[{'part':'','files':[row['path'] for row in mixed]}]
    assert B.layout_from_groups([dict(r,group='') for r in rows])==[]
    (folder/'.sleeve-references.json').write_text(json.dumps({'note':'kept'}))
    B.remember_layout(rows,layout)
    assert json.loads((folder/'.sleeve-references.json').read_text())=={'note':'kept'}
    valid=rows[:4]+[rows[-1]]
    Path(rows[-1]['path']).write_bytes(b'reference')
    B.remember_layout(valid,B.layout_from_groups(valid))
    saved=json.loads((folder/'.sleeve-references.json').read_text())
    assert saved['scan_groups']==remembered[:2] and saved['reference_files']==['Scan 8.jpeg'] and saved['note']=='kept'
    assert saved['reference_stamps']['Scan 8.jpeg']==B.reference_stamp(Path(rows[-1]['path']))
print('Arrange slots: grouping followed, mixed parts left to Sleeve, layout remembered per folder.')

# Separate single-scan CD stickers are legitimate parts of one release.
from unittest.mock import patch

with tempfile.TemporaryDirectory() as work:
    folder=Path(work)
    stickers=[{'path':str(folder/f'Scan {n}.tif'),'part':'sticker','group':str(n)} for n in (1,2)]
    with patch.object(B, 'facts_scan') as process:
        B.scan({'format':'cd'},stickers,folder)
        assert [g['files'] for g in process.call_args.args[2]] == [[r['path']] for r in stickers]
    same=[stickers[0],dict(stickers[1],path=stickers[0]['path'])]
    with patch.object(B, 'facts_scan') as process:
        try:
            B.scan({'format':'cd'},same,folder)
        except ValueError as error:
            assert "both 'sticker'" in str(error)
        else:
            raise AssertionError('The same source scan cannot fill two sticker slots.')
        process.assert_not_called()

# Unknown or mixed slots, even next to known ones, are not committed on failure.
with tempfile.TemporaryDirectory() as work:
    folder=Path(work)
    memory=folder/'.sleeve-references.json'
    sheets=[dict(path=str(folder/f'{index}.tif'),group='1',part='front') for index in range(4)]
    back=[dict(path=str(folder/'back.tif'),group='2',part='back')]
    original=sheets+back
    with patch.object(B,'facts_scan') as worker:
        B.scan({'format':'vinyl'},original,folder)
    saved=memory.read_bytes()
    for slot in ('1','3'):
        with patch.object(B,'facts_scan') as worker,patch.object(B,'remember_layout') as remember:
            try:B.scan({'format':'vinyl'},original+[dict(path=str(folder/'extra.tif'),group=slot,part='unknown')],folder)
            except ValueError as exc:assert 'Give every slot its part' in str(exc)
            else:raise AssertionError('Unknown or mixed slot passed')
            worker.assert_not_called()
            remember.assert_not_called()
            assert memory.read_bytes()==saved
    with patch.object(B,'facts_scan') as worker:
        B.scan({'format':'vinyl'},sheets[:2],folder)
        assert len(worker.call_args.args[2][0]['files'])==2
        assert memory.read_bytes()==saved
    assert len(json.loads(saved)['scan_groups'][0]['files'])==4

    # Exercise the actual window detector. Two single fronts or a split
    # stack must not be remembered as a detail merely because of their sizes.
    from PIL import Image,ImageDraw
    detail=dict(path=str(folder/'window.tif'),group='3',part='front')
    frame=Image.new('RGB',(800,480),'white')
    for item in original+[detail]:frame.save(item['path'])
    with patch.object(B,'facts_scan') as worker:
        for conflict in ([sheets[0],detail],original+[detail]):
            try:B.scan({'format':'vinyl'},conflict,folder)
            except ValueError as exc:assert "both 'front'" in str(exc)
            else:raise AssertionError('Two fronts without a window passed')
            worker.assert_not_called()
            assert memory.read_bytes()==saved
        ImageDraw.Draw(frame).rectangle((90,135,710,345),fill='black')
        frame.save(detail['path'])
        try:B.scan({'format':'cd'},[sheets[0],detail],folder)
        except ValueError as exc:assert "both 'front'" in str(exc)
        else:raise AssertionError('A printed rectangle on a CD cannot authorise duplicate fronts')
        worker.assert_not_called()
        assert memory.read_bytes()==saved
        B.scan({'format':'vinyl'},original+[detail],folder)
        assert len(worker.call_args.args[2])==2 and worker.call_args.args[0]['windowDetail']==detail['path']
        proof={Path(item['path']).name:B.reference_stamp(Path(item['path'])) for item in sheets+[detail]}
        assert all(proof.values())
        assert {'files':['window.tif'],'part':'front','window_detail_stamps':proof} in json.loads(memory.read_text())['scan_groups']

    # Rewriting a different slot cannot silently authorise a replacement.
    reference=folder/'duplicate.tif'
    reference.write_bytes(b'old')
    first=dict(path=str(reference),reference=True)
    B.remember_layout([first],[])
    stamp=json.loads(memory.read_text())['reference_stamps'][reference.name]
    before=reference.stat()
    fresh=folder/'replacement.tif'
    fresh.write_bytes(b'new')
    fresh.replace(reference)
    import os
    os.utime(reference,ns=(before.st_atime_ns,before.st_mtime_ns))
    assert stamp and B.reference_stamp(reference)!=stamp
    B.remember_layout(back,B.layout_from_groups(back))
    assert json.loads(memory.read_text())['reference_stamps'][reference.name]==stamp
    B.remember_layout([dict(path=str(reference),part='cd',group='4')],[dict(part='cd',files=[str(reference)])])
    data=json.loads(memory.read_text())
    assert reference.name not in data['reference_files'] and reference.name not in data['reference_stamps']
print('Folder memory: unresolved slots rejected, full stack and details retained, replacement detected.')
