"""Exercise the actual three command lines with isolated inputs and small local workers."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
from PIL import Image

facts = Path(__file__).parent / 'facts'
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    runner = root / 'Tests' / 'facts'
    runner.mkdir(parents=True)
    for src in facts.glob('*.py'):
        shutil.copyfile(src, runner / src.name)
    tools = root / 'Resources' / 'Tools'
    tools.mkdir(parents=True)
    files = ['left.tif', 'right.tif']
    case = dict(name='sample', folder='raw', slots=[dict(part='front', files=files)],
                expect=[dict(part='front', files=files, verdict='GOOD', thumb=[87]*576)])
    manifest = runner / 'reference.json'
    manifest.write_text(json.dumps(dict(cases=[case])))
    env = dict(os.environ, HOME=tmp, SLEEVE_TESTSCANS=tmp, PYTHONDONTWRITEBYTECODE='1')
    for key in ('SLEEVE_REFERENCE_ROOT', 'GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
        env.pop(key, None)
    (tools.parent / 'studio_bridge.py').write_text("""
import sys,json,os
from pathlib import Path
from PIL import Image
req=json.load(open(sys.argv[1]))
path=Path(req['output'])/'test'
path.mkdir()
scenario=os.getenv('SCENARIO')
def image(name, value=87):
    out=path/(name+'.png')
    Image.new('RGB',(32,32),(value,)*3).save(out)
    return str(out)
rows=[]
for group in sorted({s['group'] for s in req['inputs']}):
    inputs=[s for s in req['inputs'] if s['group']==group]
    part=inputs[0]['part']
    row=dict(path=image(group),part=part,verdict='GOOD',scans=[s['path'] for s in inputs])
    if part=='inside':
        second=image('second',130 if scenario=='changed' else 87)
        if scenario=='corrupt': Path(second).write_bytes(b'broken')
        if scenario=='truncated': Path(second).write_bytes(Path(second).read_bytes()[:-12])
        if scenario=='missing': Path(second).unlink()
        if scenario=='reused': second=row['path']
        row['panels']=[dict(path=row['path']),dict(path=second)]
        if scenario=='dropped': row['panels'].pop()
    rows.append(row)
if scenario=='subset': rows.pop()
if scenario=='incomplete': rows[0]['scans'].pop()
if scenario=='fake': rows[0]['scans'][0]=str(path/Path(rows[0]['scans'][0]).name)
if scenario=='duplicate': rows.append(rows[0])
if scenario=='extra': rows.append(dict(rows[0],part='back',path=image('extra')))
if scenario=='partial': rows[0]['partial']=True
if scenario=='failed': rows[0]['verdict']='FAILED'
if scenario=='alias': rows[-1]['path']=rows[0]['path']
if scenario=='label': rows.append(dict(part='labela',path=image('label'),scans=[rows[0]['path']],verdict='GOOD'))
(path/'Studio-processing.json').write_text(json.dumps(dict(results=[] if os.getenv('EMPTY') else rows)))
""")
    (tools / 'scan_slots.py').write_text("""
import sys,json,os
mode = os.getenv('ARRANGEMENT')
groups = [dict(part='unknown' if mode=='NAMELESS' else 'front',files=sys.argv[4:])]
if mode=='SPLIT': groups=[dict(part='front',files=[path]) for path in sys.argv[4:]]
print(json.dumps(dict(groups=[] if os.getenv('EMPTY') else groups)))
""")
    (tools / 'scan_stitch.py').write_text("""
import os
from PIL import Image
Image.new('L',(16,16),255 if os.getenv('EMPTY') else 0).save(os.environ['STITCH_CHOICE_ONLY'])
""")
    # quick.py reads committed stitch code. Keep the fixture out of the user's repository.
    commit = ['-c','user.name=Test','-c','user.email=test@example.invalid',
              '-c','commit.gpgsign=false','-c','core.hooksPath=/dev/null','commit','-qm','fixture']
    for args in (['init','-q'], [*commit,'--allow-empty'], ['add','Resources/Tools/scan_stitch.py'], commit):
        subprocess.run(['git', *args], cwd=root, env=env, check=True)
    raw = root / 'raw'
    raw.mkdir()
    def run(ok, expect, **settings):
        for script, args in [('reference',['run']), ('sorting',[]), ('quick',[])]:
            r = subprocess.run([sys.executable,str(runner/(script+'.py')),*args],
                               env=dict(env,**settings),capture_output=True,text=True,cwd=root,timeout=30)
            msg = r.stdout + r.stderr
            assert (r.returncode == 0) == ok and expect in msg, (script, msg)
            if not ok:
                assert 'ALL THE SAME' not in msg and 'No part chooses' not in msg and 'Traceback' not in msg, msg

    run(False, 'left.tif')
    Image.new('RGB',(16,16)).save(raw / files[0])
    run(False, 'right.tif')
    (raw / files[1]).touch()
    run(False, 'right.tif')
    Image.new('RGB',(16,16)).save(raw / files[1])
    run(False, 'FAIL', EMPTY='1')
    # A previous empty stitch map must not mask a fresh test with another scan.
    Image.new('RGB',(17,17)).save(raw / files[1])
    run(True, 'sample')
    for mode in ('NAMELESS', 'SPLIT'):
        status = subprocess.run([sys.executable, str(runner/'sorting.py')], env=dict(env,ARRANGEMENT=mode),
                                capture_output=True,text=True,cwd=root,timeout=30)
        assert status.returncode==2 and mode+' 1' in status.stdout, (status.returncode,status.stdout)
    missing_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD^'], cwd=root, env=env, text=True).strip()
    old = subprocess.run([sys.executable, str(runner/'quick.py'), '--against', missing_revision],
                         cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert old.returncode and 'missing scan_stitch.py' in old.stdout + old.stderr, (old.stdout, old.stderr)

    def reference(command, scenario='', fail='', options=()):
        before = manifest.read_bytes()
        result = subprocess.run([sys.executable, str(runner/'reference.py'), command, 'sample', *options],
                                cwd=root, env=dict(env, SCENARIO=scenario), capture_output=True, text=True, timeout=30)
        text = result.stdout + result.stderr
        assert 'Traceback' not in text, text
        if fail:
            assert result.returncode and fail in text and 'ALL THE SAME' not in text, (command, scenario, text)
            assert manifest.read_bytes() == before, 'failed command changed the baseline'
        else:
            assert result.returncode == 0, (command, text)

    for scenario, reason in [('incomplete','incorrect scans'), ('fake','incorrect scans'), ('duplicate','duplicate output'),
                             ('extra','unrequested part'), ('partial','incomplete output'), ('failed','incomplete output')]:
        reference('record', scenario, reason)
    # Even a baseline that forgot a slot must not turn a partial result into success.
    Image.new('RGB',(16,16)).save(raw/'inside.tif')
    case['slots'].append(dict(part='inside', files=['inside.tif']))
    manifest.write_text(json.dumps(dict(cases=[case])))
    for command in ('record', 'run'):
        reference(command, 'subset', 'missing results')
    case['expect'].append(dict(part='inside', files=['inside.tif'], verdict='GOOD', panels=2, thumb=[87]*576))
    manifest.write_text(json.dumps(dict(cases=[case])))
    reference('run')  # Legacy reference with only the first panel's fingerprint.
    for scenario, reason in [('missing','missing or unrelated PNG'), ('corrupt','unreadable PNG'),
                             ('truncated','unreadable PNG'), ('reused','duplicate PNG'), ('dropped','missing panels')]:
        reference('record', scenario, reason)
        reference('run', scenario, reason)
    reference('record')
    reference('run')
    reference('run', 'changed', 'image 2 differs')
    case['slots'] = [dict(part='sidea', files=files), dict(part='front', files=['inside.tif'])]
    manifest.write_text(json.dumps(dict(cases=[case])))
    reference('record', 'alias', 'duplicate PNG')
    reference('record', 'label')
    reference('run', 'label')
    reference('run', options=['--covers'])
    case['slots'] = [dict(part='front', files=files)]
    manifest.write_text(json.dumps(dict(cases=[case])))
    (raw / files[1]).unlink()
    run(False, 'right.tif')
    manifest.write_text(json.dumps(dict(cases=[])))
    run(False, 'No applicable parts')
print('Reference, sorting and stitch checks passed, including incomplete recordings, panel integrity and missing stitch history.')
