"""Keep the collection's legacy label rule restricted to its actual artist."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_name as n
release={'year':2020,'title':'Demo','formats':[{'name':'Vinyl'}],'labels':[{'name':'Universal Music'}],'artists':[{'name':'Another Artist'}]}
n.get=lambda url:release
assert 'universalmusic' in n.release_name('https://www.discogs.com/release/1','sidea')
release['artists']=[{'name':'Anouk'}]
assert 'goldilox' in n.release_name('https://www.discogs.com/release/1','sidea')
print('Label names stay correct for other artists; the existing collection rule keeps working.')

# renaming: a separate label gets the same name as during processing, and stays a label (it became 'Unassigned')
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'))
import studio_bridge as b
w=Path(tempfile.mkdtemp());src=w/'source_sidea_label.png';src.write_bytes(b'x');events=[]
b.emit=lambda event,**kw:events.append((event,kw))
rows=[{'path':str(src.resolve()),'part':'labela'}]
b.names_preview({'discogs':'https://www.discogs.com/release/1'},rows)
proposals=next(kw['rows'] for event,kw in events if event=='names')
assert proposals[0]['newName'].endswith('_sidea_label.png'),proposals
b.names_apply({'proposals':proposals,'output':str(w)},rows)
made=next(kw['files'] for event,kw in events if event=='outputs')
assert made[0]['part']=='labela',made
print('Separate labels keep their name and part when renamed.')
