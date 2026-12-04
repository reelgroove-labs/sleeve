import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];folder=Path(sys.argv[1]).resolve();folder.mkdir(exist_ok=True,parents=True)
script=folder/'temporary_worker.py';pidfile=folder/'worker.json'
script.write_text('import os,subprocess,time,json\np=subprocess.Popen(["/bin/sleep","120"])\nopen('+repr(str(pidfile))+',"w").write(json.dumps([os.getpid(),p.pid]))\np.wait()\n')
code='import sys;sys.path.insert(0,'+repr(str(root/'Resources'))+');import studio_bridge as b;b.run(['+repr(str(script))+'])'
p=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
for _ in range(80):
 if pidfile.exists():break
 time.sleep(.1)
assert pidfile.exists()
ids=json.loads(pidfile.read_text());p.terminate();stdout,stderr=p.communicate(timeout=5)
assert p.returncode==130,(p.returncode,stdout,stderr)
for _ in range(30):
 statuses=[subprocess.run(['/bin/ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout.strip() for pid in ids]
 if all(not st or st.startswith('Z') for st in statuses):break
 time.sleep(.1)
assert all(not st or st.startswith('Z') for st in statuses),statuses
# Parallelle onderdelen (4 dec 2026): na Stop begonnen de onderdelen die nog in de rij stonden gewoon nog.
started=folder/'gestart';started.mkdir(exist_ok=True)
part=folder/'part_worker.py'
part.write_text('import os,time,uuid\nopen('+repr(str(started))+'+"/"+uuid.uuid4().hex,"w").close()\ntime.sleep(60)\n')
code='''import sys;sys.path.insert(0,%r)
import concurrent.futures as CF,studio_bridge as b
from pathlib import Path
b.tool=lambda name,req:%r
w=Path(%r)
with CF.ThreadPoolExecutor(max_workers=2) as pool:
 jobs=[pool.submit(b.feiten_part,{},'insert',[],w,w/('job%%d'%%i)) for i in range(6)]
 for f in CF.as_completed(jobs):f.result()
'''%(str(root/'Resources'),str(part),str(folder))
p=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
for _ in range(150):
 if len(list(started.iterdir()))==2:break
 time.sleep(.1)
assert len(list(started.iterdir()))==2,list(started.iterdir())
begin=time.time();p.terminate()
try:stdout,stderr=p.communicate(timeout=20)
except subprocess.TimeoutExpired:p.kill();subprocess.run(['/usr/bin/pkill','-f',str(part)]);raise AssertionError('stoppen wacht op onderdelen in de rij')
assert p.returncode==130,(p.returncode,stdout,stderr)
assert time.time()-begin<8 and len(list(started.iterdir()))==2,(time.time()-begin,len(list(started.iterdir())))
(folder/'RESULTAAT.json').write_text(json.dumps({'cancel_stops_worker_and_descendants':True,'cancel_starts_no_waiting_parts':True},indent=2));print('Stoppen beëindigt ook onderliggende processen.')
