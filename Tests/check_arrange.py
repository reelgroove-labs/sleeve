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
    saved=json.loads((folder/'.sleeve-references.json').read_text())
    assert saved['scan_groups']==remembered and saved['reference_files']==['Scan 8.jpeg'] and saved['note']=='kept'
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
