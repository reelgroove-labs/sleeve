"""A decision on one part of a CD without a Discogs link must use the CD route, and names keep the corrected year."""
import sys,tempfile,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'Resources'
sys.path[:0]=[str(ROOT),str(ROOT/'Tools')]
import studio_bridge as B,scan_name as N
with tempfile.TemporaryDirectory() as folder:
 for fmt,tool in (('cd','scan_cd_route.py'),('cd-digipak','scan_cd_route.py'),('vinyl','scan_facts_route.py'),('','scan_facts_route.py')):
  (Path(folder)/'Studio-processing.json').write_text(json.dumps({'route':'facts','format':fmt,'release_dpi':300}))
  used=[]
  def part(req,*args,**kwargs):used.append(B.tool('scan_facts_route.py',req).name);return {'part':'front','verdict':'GOOD'}
  B.facts_part=part;B.emit=lambda *a,**k:None
  B.facts_decide({'part':'front','scans':['/tmp/a.tif'],'choice':'rotate90','path':folder+'/front.png','format':'auto','inputs':[{'part':'front'}]},Path(folder))
  assert used==[tool],(fmt,used)
 # Reprocess Part: the format and resolution of the earlier run, and the colour of the other side of the same record.
 run=Path(folder)/'run';again=Path(folder)/'again';run.mkdir();again.mkdir()
 (run/'Studio-processing.json').write_text(json.dumps({'route':'facts','format':'cd','release_dpi':300}))
 req,dpi=B.earlier_facts({'format':'auto','earlier':[str(again/'x.png'),str(run/'front.png')]});assert (req['format'],dpi)==('cd',300)
 assert B.earlier_facts({'format':'vinyl','earlier':[str(run/'front.png')]})[0]['format']=='vinyl'
 assert B.earlier_facts({'format':'auto'})==({'format':'auto'},0.0)
 for side in 'ab':(run/f'x_side{side}.png').write_bytes(b'x')
 assert B.earlier_other_side('sidea',[str(run/'x_sidea.png')])==run/'x_sideb.png'
 (again/'x_sideb.png').write_bytes(b'x');assert B.earlier_other_side('sidea',[str(again/'x_sidea.png')]) is None   # no scan run: colour copy
 (again/'x_sideb.png').unlink();(again/'Studio-processing.json').write_text(json.dumps({'route':'facts','format':'','other_side':str(run/'x_sideb.png')}))
 assert B.earlier_other_side('sidea',[str(again/'x_sidea.png')])==run/'x_sideb.png'
 scan=Path(folder)/'a.png';scan.write_bytes(b'x');rows=[];years=[]
 N.release_name=lambda url,part,extra='',year='':years.append(year) or 'name_'+part
 B.names_preview({'discogs':'https://www.discogs.com/release/1','year':'2003'},[{'path':str(scan),'part':'front'}])
 assert years==['2003'],years
print('Decision on a CD part: CD route. One part again: facts of the earlier run. Suggested names: corrected year.')
