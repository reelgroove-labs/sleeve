"""Real worker output must drive progress; save/check phases have no percentage."""
from pathlib import Path
import subprocess,json,sys
resources=Path(__file__).resolve().parents[1]/'Resources';work=Path(sys.argv[1]).resolve();work.mkdir(exist_ok=True,parents=True)
worker=work/'progress_worker.py';worker.write_text("import time\nfor line in ['[2/6] test scan','building full resolution: 4000x4000 px','  12%','  37%','  100%','done: test scan']:\n print(line,flush=True)\n time.sleep(.05)\n")
code='import sys;sys.path.insert(0,'+repr(str(resources))+');import studio_bridge as b;b.run(['+repr(str(worker))+'])'
p=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10);assert p.returncode==0,p.stderr
events=[json.loads(s) for s in p.stdout.splitlines()];progress=[e for e in events if e['event']=='progress']
assert [e['fraction'] for e in progress]==[None,0,.12,.37,None,None],progress
assert all(e['index']==2 and e['total']==6 for e in progress)
assert progress[-2]['phase']=='Saving image' and progress[-1]['phase']=='Checking and cutting out'
(work/'RESULT.json').write_text(json.dumps({'measured_worker_progress_forwarded':True,'no_invented_percentage_for_save_and_check':True},indent=2));print('Progress matches real worker messages; no percentage while saving/checking.')

worker.write_text("import sys\nprint('ValueError: Incomplete disc: 0.9% missing. Select all partial scans together.')\nsys.exit(1)\n")
p=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10)
assert p.returncode!=0 and 'RuntimeError: Incomplete disc: 0.9%' in p.stderr
print('The concrete message about missing parts stays visible in the app.')

# Structured phases clear the previous percentage; counts are actual work, not ETA.
payloads=[{'phase':'Comparing scans','fraction':.25,'scope':'preparation','unitsDone':2,'unitsTotal':8},
 {'phase':'Finishing transitions','fraction':.5,'scope':'component','unitsDone':4,'unitsTotal':8,'completedParts':1},
 {'phase':'Saving disc','fraction':None,'scope':'component'},
 {'phase':'Making names','fraction':None,'scope':'finishing','completedParts':6}]
worker.write_text('import json\nprint("[2/6] source.png")\n'+''.join('print('+repr('SLEEVE_PROGRESS '+json.dumps(payload))+')\n' for payload in payloads))
p=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10)
assert p.returncode==0,p.stderr
progress=[json.loads(line) for line in p.stdout.splitlines() if json.loads(line).get('event')=='progress']
assert [event['fraction'] for event in progress]==[None,.25,.5,None,None]
assert progress[1]['scope']=='preparation' and progress[1]['index'] is None
assert progress[2]['unitsDone']==4 and progress[2]['completedParts']==1
assert progress[-1]['index'] is None and progress[-1]['completedParts']==6
print('Real step counts, unknown saving time and finishing are passed on separately.')

# Interleaved workers carry their own index, rather than a shared legacy prefix.
payloads=[{'phase':'Building image','fraction':.25,'componentIndex':1,'componentTotal':6,'activeParts':3,'completedParts':0},
 {'phase':'Opening scans','fraction':.5,'componentIndex':3,'componentTotal':6,'activeParts':3,'completedParts':1}]
worker.write_text('import json\n'+''.join('print('+repr('SLEEVE_PROGRESS '+json.dumps(payload))+')\n' for payload in payloads))
p=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10);assert p.returncode==0,p.stderr
progress=[json.loads(line) for line in p.stdout.splitlines() if json.loads(line).get('event')=='progress']
assert [row['index'] for row in progress]==[1,3] and all(row['total']==6 and row['activeParts']==3 for row in progress)
assert progress[-1]['completedParts']==1
print('Parallel indexes and real counts stay linked to the right part.')
