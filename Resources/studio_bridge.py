#!/usr/bin/env python3
"""Local job adapter for Sleeve. JSON lines on stdout; no AI calls."""
import atexit,contextlib,ctypes,threading,datetime,functools,io,json,os,re,shutil,signal,subprocess,sys,traceback,urllib.parse,uuid
from pathlib import Path
from copy import deepcopy
TOOLS=Path(__file__).parent/'Tools'
try:
 import numpy,cv2,PIL
except ImportError:
 print(json.dumps({'event':'error','message':'The image components are missing. Reinstall Sleeve from the complete download.'}),flush=True)
 raise SystemExit(1)
os.environ['SLEEVE_IMAGE_PYTHON']=sys.executable
sys.path.insert(0,str(TOOLS))
from cd_ocr import location as text_runtime
try:
 text_runtime.initialize()
except RuntimeError as error:
 print(json.dumps({'event':'error','message':str(error)}),flush=True)
 raise SystemExit(1)
import scan_legacy
PARTS={'front','back','inside','insert','insert_left','insert_right','inlay','sidea','sideb','sidec','sided','cd','cd1','cd2','sticker','labela','labelb','labelc','labeld'}
EXTS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.webp'}
# CD names; vinyl does not use them
CD_PARTS={'tray','outside','spine','obi','innersleeve','poster','slipcasefront','slipcaseback','extra'}|{f'{p}_{n:02d}' for p in ('booklet','extra','inside') for n in range(1,41)}
PARTS|=CD_PARTS
EVENT_STREAM=sys.stdout
CHECKING_AFTER_PROCESS=False
PENDING_COMPLETION=None
JOB_OUTPUTS={}
JOB_WARNINGS=[]
child=None
OCR_CHILDREN=set()
EMIT_LOCK=threading.Lock()
STOPPED=threading.Event()   # stopped by you: parts that are still waiting do not start any more
try:os.setpgid(0,0)
except OSError:pass

# Fact: scanning the same sleeve twice gave up to about 2 mm difference (Fire back, two rounds: 312.1 and 310.4 mm;
# cardboard is not equally flat every time). Smaller differences are measuring noise, not a cutting error.
SAME_PRINT_MM=2.5
# Fact: inserts of one release are sometimes different sheets (booklet 291 mm, loose sheet 300 mm: 9 mm difference).
# If the difference is smaller than this, it is more likely the same sheet cut differently.
SAME_SHEET_MM=6.0

TAG_SRGB=False   # only for new images (scan, colour); a renamed copy stays byte for byte the same
def emit(event,**kwargs):
 global PENDING_COMPLETION
 if event=='outputs':
  for file in kwargs.get('files',[]):
   try:
    if TAG_SRGB:import scan_icc;scan_icc.tag_srgb(file['path'])   # sRGB profile in every newly made PNG (archive)
   except Exception as error:JOB_WARNINGS.append(f"no color profile added to {os.path.basename(file.get('path',''))}: {error}")
   # A final check may amend a list of reasons in place. Keep an actual
   # snapshot of the file information that the app has received.
   JOB_OUTPUTS[file['path']]=deepcopy(file)
 if event=='warning':JOB_WARNINGS.append(kwargs.get('message',''))
 if event=='complete' and CHECKING_AFTER_PROCESS:
  PENDING_COMPLETION=kwargs;return
 # one write per message, under a lock: parts run in parallel and must not mix their lines (then the app cannot read
 # the message and a part is missing)
 line=json.dumps({'event':event,**kwargs},ensure_ascii=False)+'\n'
 with EMIT_LOCK:
  EVENT_STREAM.write(line);EVENT_STREAM.flush()

def timed_facts_part(req,part,files,output,work,*args,**kwargs):
 emit('partStarted',part=part,partID=work.name)
 try:
  return facts_part(req,part,files,output,work,*args,**kwargs)
 finally:
  emit('partFinished',partID=work.name)

def cancel(signum,frame):
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 # Fact (4 Dec 2026): SystemExit waits for all parts in the queue; without this they simply started after 'Stop'.
 STOPPED.set()
 last=threading.Timer(10,os._exit,(130,));last.daemon=True;last.start()   # if something still hangs: really done after 10 s
 for process in [child,*list(OCR_CHILDREN)]:
  if process is not None and process.poll() is None:
   try:os.killpg(process.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 if os.getpgrp()==os.getpid():
  try:os.killpg(os.getpgrp(),signal.SIGTERM)
  except ProcessLookupError:pass
 # the stop signal can arrive in the middle of emit(): then do not wait for the lock
 if EMIT_LOCK.acquire(timeout=1):
  EMIT_LOCK.release();emit('error',message='Processing stopped by you. Files already made are kept.')
 raise SystemExit(130)
signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)

def release_url(value):
 p=urllib.parse.urlparse(value.strip())
 if p.scheme not in ('http','https') or p.hostname not in ('discogs.com','www.discogs.com') or not re.search(r'/(release|master)/\d+',p.path):
  raise ValueError('Enter the Discogs link of the right release.')
 return value.strip()

# CD separately (owner's decision): with format cd, sorting and cutting go to own CD files and unreadable input is
# converted; vinyl does not pass here.
CD_TOOLS={'scan_slots.py':'scan_cd.py','scan_facts_route.py':'scan_cd_route.py'}
def release_is_cd(url):
 try:
  import scan_release as RI;return RI.info(release_url(url)).get('format')=='cd'
 except Exception:return False
def is_cd(req):
 f=str(req.get('format') or '')
 if f=='cd' or f.startswith('cd-'):return True
 if f not in ('','auto'):return False
 # 'auto' (the app): CD if there is a CD slot, or if the Discogs release is a CD
 if req.get('packaging')=='maxi' or any(str(r.get('part') or '') in ('cd','cd1','cd2') for r in req.get('inputs') or []):return True
 return bool(req.get('discogs')) and release_is_cd(req['discogs'])
def tool(name,req):
 cd=CD_TOOLS.get(name) if is_cd(req) else None
 return TOOLS/(cd if cd and (TOOLS/cd).exists() else name)
def cd_readable(paths):
 import scan_cd_input
 cache=Path.home()/'Library/Caches/com.repriselabs.Sleeve/cd-input';cache.mkdir(parents=True,exist_ok=True)
 out={}
 for p in paths:
  use=scan_cd_input.readable(p,str(cache))[0]
  if Path(use).suffix.lower() not in EXTS:use=scan_cd_input.png_copy(p,str(cache))   # psd and the like: CD only
  out[p]=use
 return out

def inputs(req):
 rows=req.get('inputs',[])
 if not rows:raise ValueError('Add images first.')
 seen=set();out=[]
 for row in rows:
  p=Path(row['path']).expanduser().resolve()
  if not p.is_file() or p.suffix.lower() not in EXTS:raise ValueError('This image isn’t available: '+p.name)
  if str(p) in seen:continue
  seen.add(str(p));out.append(dict(row,path=str(p),part=row.get('part','front') if row.get('part') in PARTS|{'unknown'} else 'unknown'))
 return out

def job_folder(req,label):
 parent=Path(req['output']).expanduser().resolve()
 if not parent.is_dir():raise ValueError('Choose an existing output folder.')
 stamp=datetime.datetime.now().strftime('%Y-%m-%d %H.%M.%S')
 for number in range(1,1000):
  p=parent/(label+' '+stamp+(' '+str(number) if number>1 else ''))
  try:p.mkdir();return p
  except FileExistsError:continue
 raise ValueError('A new output folder couldn’t be created.')

def run(args):
 global child
 emit('status',message='Processing runs on your Mac.')
 stage='Processing';index=None;total=None;resource_error=None
 child=subprocess.Popen([sys.executable,*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
 for line in child.stdout:
  text=line.rstrip()
  if text.startswith('SLEEVE_PROGRESS '):
   try:payload=json.loads(text[len('SLEEVE_PROGRESS '):])
   except ValueError:continue
   phase=payload.get('phase','Processing');scope=payload.get('scope','component');fraction=payload.get('fraction')
   if not isinstance(fraction,(float,int)) or not 0<=fraction<=1:fraction=None
   if isinstance(payload.get('componentTotal'),int):total=payload['componentTotal']
   component=payload.get('componentIndex',index) if scope=='component' else None
   active=payload.get('activeParts',1)
   current_stage=f'Part {component} of {total}' if component is not None and total else stage
   emit('progress',fraction=fraction,index=component,total=total,phase=phase,scope=scope,unitsDone=payload.get('unitsDone'),unitsTotal=payload.get('unitsTotal'),completedParts=payload.get('completedParts'),activeParts=active,detail=payload.get('detail',''))
   emit('status',message=(current_stage+' · ' if scope=='component' else '')+phase)
   emit('log',message=phase+(f" · {payload['unitsDone']} / {payload['unitsTotal']}" if payload.get('unitsTotal') else ''))
   continue
  if text.startswith(('ValueError: Not enough free disk space','ValueError: A single scan','ValueError: Incomplete disc','ValueError: The disc extends beyond')):resource_error=text.split(': ',1)[1]
  if text:
   emit('log',message=text)
   if any(word in text.lower() for word in ('not available','not reliabl','failed')):emit('warning',message=text)
   m=re.match(r'\[(\d+)/(\d+)\]\s*(.*)',text)
   if m:
    index=int(m[1]);total=int(m[2]);stage='Part '+m[1]+' of '+m[2]
    emit('progress',fraction=None,index=index,total=total,phase='Aligning and merging')
    emit('status',message=stage+': '+m[3][:150])
   elif re.fullmatch(r'\s*\d+%',text):
    percent=int(text.strip()[:-1])
    if percent<100:
     emit('progress',fraction=percent/100,index=index,total=total,phase='Building image')
     emit('status',message=stage+' · building image')
    else:
     emit('progress',fraction=None,index=index,total=total,phase='Saving image')
     emit('status',message=stage+' · image built; saving…')
   elif 'building full resolution:' in text:
    emit('progress',fraction=0,index=index,total=total,phase='Building image')
    emit('status',message=stage+' · '+text)
   elif text.startswith('done:'):
    emit('progress',fraction=None,index=index,total=total,phase='Checking and cutting out')
    emit('status',message=stage+' · checking merged scan…')
 rc=child.wait();child=None
 if rc and resource_error:raise RuntimeError(resource_error)
 if rc:raise RuntimeError('Processing stopped on a check error. See the log; nothing is marked complete unless it is.')

def layout_from_groups(rows):
 """Slots from the app: scans you dragged into one slot form one part. The part of the slot (Front, Side A …) is
 fixed; without a part Sleeve determines the kind itself. References do not count."""
 groups={}
 for row in rows:
  key=str(row.get('group') or '').strip()
  if key and not row.get('reference'):groups.setdefault(key,[]).append(row)
 layout=[]
 for members in groups.values():
  parts={m.get('part') for m in members}
  layout.append({'part':parts.pop() if len(parts)==1 and parts<=PARTS else '','files':[m['path'] for m in members]})
 return layout

def reference_stamp(path, saved_ns=None):
 # Match the file identity checked by SavedScanLayout without reading a large TIFF again.
 try:info=path.stat()
 except OSError:return ''
 if saved_ns is not None and max(info.st_mtime_ns,info.st_ctime_ns)>saved_ns:return ''
 return f'{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}'

def remember_layout(rows,layout):
 """Remember the arrangement per source folder (.sleeve-references.json), so the slots are filled right away next
 time. If writing fails (read-only), skip it."""
 if any(group.get('part') not in PARTS for group in layout):return
 parent=Path(rows[0]['path']).parent
 if any(Path(row['path']).parent!=parent for row in rows):
  emit('log',message='Layout spans multiple source folders. Use a project to keep this arrangement.')
  return
 p=parent/'.sleeve-references.json'
 try:
  source=Path(scan_legacy.find(p))
  data=scan_legacy.load(p) if source.exists() else {}
  selected={Path(row['path']).name for row in rows}
  groups=[dict(group,files=[Path(path).name for path in group['files']]) for group in layout]
  # A partial import must not split a saved multi-scan cover into two fronts.
  # Keep the complete layout on disk; the current run still uses the selection.
  previous=[g for g in data.get('scan_groups') or [] if g.get('part') in PARTS and g.get('files')]
  if any(selected.intersection(g['files']) and not selected.issuperset(g['files']) for g in previous):
   emit('log',message='Only part of a saved slot was selected. The full folder arrangement was kept.')
   return
  positions={name:i for i,g in enumerate(previous) for name in g['files']}
  untouched=[g for g in previous if selected.isdisjoint(g['files'])]
  if untouched:
   groups.extend(untouched)
   groups.sort(key=lambda g:min((positions.get(name,len(previous)) for name in g['files']),default=len(previous)))
  data['scan_groups']=groups
  data['reference_files']=[name for name in data.get('reference_files') or [] if name not in selected]
  data['reference_files']+=[Path(r['path']).name for r in rows if r.get('reference')]
  stamps=data.get('reference_stamps') or {}
  keep={}
  for name in data['reference_files']:
   if name in selected:keep[name]=reference_stamp(parent/name)
   elif name in stamps:keep[name]=stamps[name]
   else:keep[name]=reference_stamp(parent/name,source.stat().st_mtime_ns)
  data['reference_stamps']=keep
  temporary=p.with_name(p.name+'.'+uuid.uuid4().hex)
  try:
   temporary.write_text(json.dumps(data,ensure_ascii=False,indent=1))
   temporary.replace(p)
  finally:temporary.unlink(missing_ok=True)
 except (OSError,ValueError):
  emit('log',message='Layout not remembered (folder not writable).')

def order_booklet_pages(rows):
 """Keep other components in place while restoring numbered pages to slot order."""
 positions=[i for i,row in enumerate(rows) if row.get('part')=='insert' and row.get('occurrence')]
 ordered=sorted((rows[i] for i in positions),key=lambda page:page['occurrence'])
 for index,page in zip(positions,ordered):rows[index]=page

def report_outputs(folder,mapping=None,partial=False,part=None,parts=None,occurrences=None):
 files=[];components={}
 try:components={r['name']:r for r in json.loads((folder/scan_legacy.PARTS_FILE).read_text()).get('files',[]) if isinstance(r,dict) and 'name' in r}
 except (OSError,ValueError,TypeError):pass
 for p in sorted(folder.glob('*')):
  if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in EXTS:
   match=re.search(r'_(side[abcd]|cd\d*|front|back|inside|insert|inlay|sticker)(?:'+scan_legacy.COLOUR_COPY+r')?(?:_\d+)?$',p.stem)
   files.append({'path':str(p),'source':(mapping or {}).get(str(p),components.get(p.name,{}).get('source','')),'partial':partial,'part':part or (parts or {}).get(p.name) or (match[1] if match else components.get(p.name,{}).get('part','unknown'))})
   if files[-1]['part']=='insert' and (occurrences or {}).get(files[-1]['source']):
    files[-1]['occurrence']=occurrences[files[-1]['source']]
 if occurrences:order_booklet_pages(files)
 emit('outputs',files=files)
 return files

def reference_photos(req,work):
 import scan_discogs as D,scan_name as N
 url=release_url(req.get('discogs',''))
 emit('status',message='Fetching reference photos from Discogs…')
 title,images=D.release_images(url)
 if not images:raise ValueError('This release has no reference photos available. Choose your own photo.')
 import cv2
 refs=[]
 folder=work/'references';folder.mkdir(exist_ok=True)
 for i,img in enumerate(images):
  p=folder/f'Photo {i+1}.png';cv2.imwrite(str(p),img);refs.append({'path':str(p),'title':f'Photo {i+1}'})
 emit('references',files=refs,message=title)

def part_time_limit(files):
 """Fact: a part is ready within minutes; how long depends on the amount of image. If it takes much longer (15 minutes
 plus 1.5 s per megapixel of scans), something hangs and will not recover: stop and report, so the other parts and
 the app go on."""
 if os.environ.get('SLEEVE_PART_TIMEOUT'):return float(os.environ['SLEEVE_PART_TIMEOUT'])
 mpx=0.0
 try:
  from PIL import Image;Image.MAX_IMAGE_PIXELS=None
  for f in files:
   with Image.open(f) as im:mpx+=im.size[0]*im.size[1]/1e6
 except Exception:pass
 return 900+1.5*mpx

def release_packaging(req):
 pk=req.get('packaging') or ''
 if pk in ('','auto') and req.get('discogs'):
  try:
   if is_cd(req):import scan_cd;pk=scan_cd.release_packaging(release_url(req['discogs']))
   else:import scan_release as RI;pk=RI.info(release_url(req['discogs'])).get('packaging','')
  except Exception as e:emit('log',message=f'Packaging not read from Discogs: {e}')
 return pk

def release_format(req,parts):
 """Resolve unambiguous slots once for the crop route and the final checks."""
 fmt=req.get('format') if req.get('format') in ('cd','vinyl') else ('cd' if any(part.startswith('cd') for part in parts) else '')
 pk=release_packaging(req)
 if pk=='maxi' and fmt!='vinyl':fmt='cd-maxi'
 elif pk in ('slimjewel','superjewel','digipak','digisleeve','cardsleeve') and (fmt=='cd' or req.get('format')=='cd' or (not fmt and req.get('mediaKind')=='cd')):fmt='cd-'+pk
 elif (not fmt and req.get('mediaKind')!='cd'
       and (any(part.startswith(('side','label')) for part in parts)
            or (parts and all(part=='insert' for part in parts) and pk in ('','auto','sleeve','gatefold')))
       and not is_cd(req)):fmt='vinyl'
 return fmt

def run_facts(output):
 """Format and resolution this folder was made with (for a later decision: same facts)."""
 try:
  data=scan_legacy.load(Path(output)/'Studio-processing.json')
  if data.get('route')=='facts' and 'format' in data:
   fmt=data['format']
   # Older Automatic runs saved a blank format even for a record and its label.
   if not fmt:
    parts=[row.get('part') or '' for row in data.get('results') or []]
    if any(part.startswith(('side','label')) for part in parts) and not any(part in CD_DISC_PARTS for part in parts):
     fmt='vinyl'
   return fmt,float(data.get('release_dpi') or 0.0)
 except (OSError,ValueError,TypeError):pass
 return None

def earlier_facts(req):
 """One part again: what the run of the earlier version knew. The part on its own does not show that the release is a
 CD, and not which resolution the other scans have."""
 known=next((k for k in (run_facts(Path(p).parent) for p in req.get('earlier') or []) if k),None)
 if known and known[0]=='vinyl' and (req.get('format') or 'auto')=='auto':
  req=dict(req,format='vinyl')
 if known and known[0].startswith('cd') and (req.get('format') or 'auto') in ('auto','cd'):
  req=dict(req,format='cd')
  family=known[0].removeprefix('cd-')
  if family in ('maxi','cardsleeve') and (req.get('packaging') or 'auto')=='auto':
   req['packaging']=family
 return req,(known[1] if known else 0.0)

def previous_digipak_front(folders):
 for folder in dict.fromkeys(map(Path,folders)):
  try:
   data=scan_legacy.load(folder/'Studio-processing.json')
  except (OSError,ValueError,TypeError):
   continue
  paths=[row['path'] for row in data.get('inputs',[]) if row.get('part')=='front'
         and not row.get('reference') and row.get('path')]
  if len(paths)==1 and Path(paths[0]).is_file():return paths[0]
 return None

def label_grown(side_result):
 """How many mm the label on this side was enlarged all around (retouch of the side), 0 if not. A separate label from
 that side gets its own size back (scan_facts_route --label-enlarged-mm)."""
 applied=(side_result or {}).get('applied') or ''
 return 1.0 if 'paper label and printing enlarged 1 mm' in applied or rim_only(side_result) else 0.0


def rim_only(side_result):
 return 'paper label rim enlarged 1 mm' in ((side_result or {}).get('applied') or '')

def side_result_for(output,path):
 """The result of the part that made this file (Studio-processing.json in that folder), or None."""
 try:
  data=scan_legacy.load(Path(output)/'Studio-processing.json')
  return next((r for r in data.get('results',[]) if r.get('path') and Path(r['path'])==Path(path)),None)
 except (OSError,ValueError,TypeError):return None

def label_parent(part,files):
 """A retry can write to a different folder from the original merged side."""
 if part not in ('labela','labelb','labelc','labeld') or len(files)!=1:return None
 source=Path(files[0])
 if source.suffix.lower()!='.png':return None
 parent=side_result_for(source.parent,source)
 if parent and parent.get('part')=='side'+part[-1]:return parent


def label_options(parent):
 """Use the same physical measurements on export, retry and rotation."""
 if not parent:return {}
 return dict(label_enlarged_mm=label_grown(parent),rim_enlarged=rim_only(parent),
             parent_spindle=parent.get('vinyl_label_spindle'))


def size_warning(item, first, second):
 message=f'Record diameters differ ({first:g} and {second:g} mm). Automatic matching was not possible. Check both outer edges.'
 incomplete_check(item,message)
 emit('warning',message=message)


def same_record_size(by_part):
 """Sleeve 0.5.58, fact: side A and B of one record are the same size. The outer edge of transparent vinyl is not seen
 equally sharp in every direction (Hotel New York 2022 magenta: up to 1 mm inwards in the same sectors, slightly
 different directions on the circle per side: A 294.6 / B 295.3 mm). If the difference is more than 0.3 mm, the
 larger side gets the size of the smaller one (which certainly stays inside the rounded edge), with the reason.
 Returns the adjusted results."""
 sys.path.insert(0,str(TOOLS));import scan_facts_route as FR_
 out=[]
 for pa,pb in (('sidea','sideb'),('sidec','sided')):
  ra,rb=(by_part.get(pa) or [None])[0],(by_part.get(pb) or [None])[0]
  if not(ra and rb and ra.get('size_mm') and rb.get('size_mm')):continue
  da,db=ra['size_mm'][0],rb['size_mm'][0]
  if abs(da-db)<=0.3+1e-8:continue
  big,small=(ra,rb) if da>db else (rb,ra)
  try:
   new_mm=FR_.trim_disc(big['path'],small['size_mm'][0],float(big['dpi']))
  except Exception as e:
   size_warning(big,da,db)
   out.append(big)
   emit('log',message=f'{big.get("part")}: could not be trimmed to the size of {small.get("part")}: {e}')
   continue
  big['applied']=((big.get('applied') or '')+f' cut to the size of side {small.get("part")[4:].upper()} (same record: {max(da,db)} -> {new_mm} mm)').strip()
  big['size_mm']=[new_mm,new_mm];out.append(big)
 return out

def orient_record_from_label(record, label, *, reverse=False):
 """Transfer confirmed orientation between a record and its matching label."""
 import math
 from PIL import Image
 import scan_discogs as SD
 target,source=(label,record) if reverse else (record,label)
 reasons=target.get('why') or []
 if reverse:
  evidence=record.get('upright') or {}
  if evidence.get('verdict')!='GOOD' or not evidence.get('read_upright'):return False
  if record.get('part','')[-1:]!=label.get('part','')[-1:]:return False
 if (not record.get('path') or not label.get('path') or source.get('verdict')!='GOOD'
     or not any(reason.startswith('which way is up:') for reason in reasons)):
  return False
 path=Path(record['path'])
 Image.MAX_IMAGE_PIXELS=None
 with Image.open(label['path']) as ref:
  ref_size=ref.size;ref_dpi=ref.info.get('dpi')
  ref.thumbnail((1100,1100))
  reference=cv2.cvtColor(numpy.asarray(ref.convert('RGB')),cv2.COLOR_RGB2BGR)
 with Image.open(path) as image:
  dpi=image.info.get('dpi')
  if not dpi or not ref_dpi or min(*dpi,*ref_dpi)<=0:return False
  width,height=(round(n*d/r*1.15) for n,d,r in zip(ref_size,dpi,ref_dpi))
  if width>=image.width*.55 or height>=image.height*.55:return False
  x,y=image.width//2,image.height//2
  center=image.crop((x-width//2,y-height//2,x+width//2,y+height//2))
  center.thumbnail((1200,1200))
  preview=cv2.cvtColor(numpy.asarray(center.convert('RGB')),cv2.COLOR_RGB2BGR)
  found=SD.matches(preview,[reference],with_coverage=True)
  if not found:return False
  points,_,matrix,coverage=found[0]
  scale=math.hypot(*matrix[:,0])
  spindle=record.get('vinyl_label_spindle') or {}
  label_sources={Path(scan).name for scan in label.get('scans') or []}
  # The plate preview includes a belt of vinyl, which counts against
  # coverage even when the matched paper is the very same source label.
  same_measured_label=(spindle.get('source') in label_sources
                       and spindle.get('coverage',0.)>=.72
                       and points>=500 and coverage>=.22)
  if points<100 or (coverage<.25 and not same_measured_label) or not .72<scale<1.38:return False
  angle=math.degrees(math.atan2(matrix[1,0],matrix[0,0]))%360
  if reverse:
   angle=(-angle)%360
   path=Path(label['path'])
   dpi=ref_dpi
  exact=round(angle/90)*90%360
  if abs((angle-exact+180)%360-180)<.15:angle=exact
  if angle:
   center=None
   if reverse:
    with Image.open(path) as original:image=original.copy()
   output=path.with_name(f'.upright-{uuid.uuid4().hex}.png')
   try:
    if angle in (90,180,270):
     rotated=image.transpose({90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}[angle])
    else:
     rotated=image.rotate(-angle,Image.Resampling.BICUBIC)
    rotated.save(output,dpi=dpi,icc_profile=image.info.get('icc_profile'))
    output.replace(path)
   finally:
    output.unlink(missing_ok=True)
 description='verified record centre' if reverse else 'separately verified label'
 record=target
 record['why']=[reason for reason in reasons if not reason.startswith('which way is up:')]
 record['verdict']='DOUBT' if record['why'] else 'GOOD'
 record['choices']=[choice for choice in record.get('choices',[]) if not choice.startswith('rotate')] if record['why'] else []
 record['upright']={'verdict':'GOOD','rotate_clockwise':round(((record.get('upright') or {}).get('rotate_clockwise') or 0)+angle,2)%360,
                    'read_upright':[f'{description} ({points} matching points)']}
 record['applied']=(record.get('applied','')+' upright from the '+description).strip()
 return True


def review_saved_vinyl(result):
 """Also run on resumed files, after the last operation that can change pixels."""
 from scan_vinyl_final import audit_export
 try:
  warning=audit_export(result)
 except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError,KeyError,IndexError) as error:
  result['vinyl_export_check']={'status':'unmeasured'}
  warning=f'The final vinyl file could not be checked: {error}'
 if warning:
  incomplete_check(result,warning)
  emit('warning',message=f'{result["part"]}: {warning}')
  return
 audit=result.get('vinyl_export_check') or {}
 if audit.get('status')!='checked':return
 notes=[audit.get('repair')]
 cast=audit.get('corner_cast')
 if cast:
  notes.append(f"Faint backing colour at the {cast['corner']} corner ({cast['depth_px']} px). Paper preserved.")
 for note in notes:
  if note and note not in (result.get('applied') or ''):
   result['applied']='; '.join(filter(None,[result.get('applied'),note]))
   emit('log',message=f'{result["part"]}: {note}')


def saved_opening(result, measurements=None):
 """Reuse only unrounded measurements from this pass over the final files."""
 from scan_label import exported_spindle_diameter
 key=(result['path'],result['dpi'])
 if measurements is not None and key in measurements:return measurements[key]
 try:diameter=exported_spindle_diameter(*key)
 except (OSError,ValueError,cv2.error):diameter=None
 if measurements is not None:measurements[key]=diameter
 return diameter


def source_opening(result):
 source=result.get('vinyl_label_spindle') or {}
 native=result.get('source_spindle')
 diameter=source.get('diameter_mm')
 if not diameter and native:diameter=2*native[2]*25.4/result['dpi']
 return diameter


def verify_vinyl_spindle(result, *, measurements=None):
 """Check the saved opening after levelling, size and colour adjustments."""
 if (not result.get('path') or not result.get('dpi')
     or (result.get('decision') or {}).get('crop') in ('keep','square')):return None
 source=result.get('vinyl_label_spindle') or {}
 expected=source_opening(result)
 if not expected:return None
 source_name=source.get('source') or result.get('spindle_source') or Path((result.get('scans') or [''])[0]).name
 diameter=saved_opening(result,measurements)
 result['vinyl_spindle_audit']={'source':source_name,'source_mm':round(expected,2),
                               'png_mm':round(diameter,2) if diameter is not None else None}
 if diameter is None:return 'Centre hole: the saved PNG has no measurable enclosed opening.'
 if abs(diameter-expected) > max(.10, 2*25.4/result['dpi']):
  return f'Centre hole: {diameter:.2f} mm in the saved PNG, {expected:.2f} mm in the raw scan.'
 return None


def check_record_and_label_openings(results, *, measurements=None):
 """Keep a conflicting unverified opening visible in Final Check."""

 parts={r['part']:r for r in results if r.get('path') and r.get('dpi')
        and r.get('verdict') in ('GOOD','DOUBT') and not r.get('partial')
        and (r.get('decision') or {}).get('crop') not in ('keep','square')}
 for side in 'abcd':
  record,label=parts.get('side'+side),parts.get('label'+side)
  if not record or not label:continue
  pair=(record,label)
  measured=[]
  confirmed=[]
  for item in pair:
   diameter=saved_opening(item,measurements)
   expected=source_opening(item)
   measured.append(diameter)
   confirmed.append(bool(expected and diameter and
                          abs(diameter-expected)<=max(.10,2*25.4/item['dpi'])+1e-8))
   if diameter is None:
    warning='Centre hole: the saved PNG has no measurable enclosed opening.'
    if warning not in (item.get('why') or []):
     incomplete_check(item,warning)
     yield item,warning
  if None in measured or abs(measured[0]-measured[1]) <= max(.25, 4*25.4/min(record['dpi'],label['dpi'])):
   continue
  # The independently supported member of the pair need not be rechecked.
  suspect=label if confirmed[0] and not confirmed[1] else record
  suspect['unconfirmed_spindle_difference']={'record_mm':round(measured[0],2),'label_mm':round(measured[1],2)}
  warning=(f'Centre hole: {measured[0]:.2f} mm on the record and {measured[1]:.2f} mm on its loose label. '
           'Check the difference against the original scans.')
  incomplete_check(suspect,warning)
  yield suspect,warning


def verify_reprocessed_opening(result,parent):
 """Only this new result is being returned. Do not edit the earlier record."""
 measurements={}
 warning=verify_vinyl_spindle(result,measurements=measurements)
 if warning:incomplete_check(result,warning)
 if parent:
  for suspect,warning in check_record_and_label_openings([deepcopy(parent),result],measurements=measurements):
   if suspect is not result:
    if suspect.get('unconfirmed_spindle_difference'):
     result['unconfirmed_spindle_difference']=suspect['unconfirmed_spindle_difference']
    else:
     warning='Centre hole: the saved record opening could not be measured for comparison.'
    incomplete_check(result,warning)


CD_DISC_PARTS={'cd','cd1','cd2'}
PAPER_PARTS={'front','back','inside','insert','insert_left','insert_right','inlay','outside',
             'innersleeve','poster','slipcasefront','slipcaseback','obi'}


def waits_for_paper_check(result):
 return (result.get('verdict') in ('GOOD','DOUBT') and bool(result.get('path'))
         and (result.get('part') in PAPER_PARTS or re.fullmatch(r'(?:inside|booklet)_\d+',result.get('part','')))
         and (result.get('decision') or {}).get('crop')!='keep')


def waits_for_disc_check(result):
 return (result.get('verdict') in ('GOOD','DOUBT') and result.get('path')
         and result.get('part') in CD_DISC_PARTS and len(result.get('scans') or [])==1
         and (result.get('dpi') or 0)>=300 and (result.get('decision') or {}).get('crop') not in ('keep','square'))


def waits_for_source_check(result):
 return waits_for_paper_check(result) or waits_for_disc_check(result)


def incomplete_check(result, message):
 if result.get('verdict')=='GOOD':result['verdict']='DOUBT'
 reasons=result.setdefault('why',[])
 if message not in reasons:reasons.append(message)
 if 'keep' not in (result.get('choices') or []):result['choices']=['keep']+list(result.get('choices') or [])


def verify_disc_file(result):
 from scan_disc_chroma_boundary import repair_printed_disc
 part=result['part']
 part_id=f'disc-check-{uuid.uuid4().hex[:8]}'
 emit('partStarted',part=part,partID=part_id)
 emit('status',message=f'{part}: comparing the printed circle with the raw scan…')
 threads=cv2.getNumThreads()
 try:
  cv2.setNumThreads(2)
  review=repair_printed_disc(result['path'],result['scans'][0],result['dpi'],
                             rim_trim_px=result.get('light_outer_rim_trimmed_px',0))
 except (OSError,ValueError,MemoryError,cv2.error) as error:
  result['printed_rim_audit']=dict(status='unmeasured',reason=str(error))
  incomplete_check(result,'The printed CD rim could not be checked against the scan. Retry the check.')
  emit('log',message=f'{part}: printed circle check unavailable: {error}')
  return
 finally:
  cv2.setNumThreads(threads)
  emit('partFinished',partID=part_id)
 if review:
  result['printed_rim_audit']=review
  if review['status']!='verified':
   incomplete_check(result,review['reason'])
   return
  result['size_mm']=review['size_mm']
  note='centred the crop on the measured printed circle'
  result['applied']='; '.join(filter(None,(result.get('applied'),note)))
  emit('log',message=f'{part}: {note}')


def paper_revision(path):
 try:
  info=Path(path).stat()
  return info.st_ino,info.st_size,info.st_mtime_ns
 except OSError:
  return None


def remeasure_cd_paper(path,scans,dpi,previous,*,card,part,printed_face,folded,excluded,check_text):
 """Read the last saved export. No method in this pass may change its pixels."""
 from scan_paper_border_review import verify_and_repair
 from scan_paper_face_confirmation import confirm_reported_paper_edges
 from scan_paper_text import verify_text_margin
 back=card and part=='back'
 options=dict(excluded=excluded,allow_repair=False)
 review=verify_and_repair(path,scans,dpi,printed_face=printed_face,**options)
 if printed_face:
  review=confirm_reported_paper_edges(path,scans,dpi,review,card=card,folded_edge=folded,
                                     maxi=printed_face=='cd-maxi' and part in ('front','insert'),card_back=back)
 if card and part in ('front','back'):
  from scan_card_print_band import check_remaining
  from scan_card_transition import confirm_transition
  review=check_remaining(path,scans,dpi,review,(*excluded,folded),can_extend=False)
  for repair in previous.get('repaired',()):
   if (repair.get('kind') in ('mixed print and shadow transition','opposite print transitions at a fold')
       and repair['side'] not in (*excluded,folded)):
    review=confirm_transition(path,scans,dpi,review,repair,back)
 margin={}
 if check_text:
  margin=verify_text_margin(path,scans,dpi,**options,maxi=printed_face=='cd-maxi',
                            card_back=back and folded!='bottom')
 return review,margin


def verify_paper_file(result, *, excluded=(), allow_repair=True, check_text=True, straight_card=False, flat_cd=False,
                      paper_format=''):
 from scan_paper_border_review import repair_confirmed_card_step, recover_reported_print, verify_and_repair
 from scan_paper_text import verified_tight_margin, verify_text_margin
 part=result['part']
 part_id=f'paper-check-{uuid.uuid4().hex[:8]}'
 emit('partStarted',part=part,partID=part_id)
 emit('status',message=f'{part}: checking the final cut against the raw scan…')
 thread_count=cv2.getNumThreads()
 try:
  cv2.setNumThreads(2)
  options=dict(excluded=excluded,allow_repair=allow_repair)
  cd_paper=paper_format.startswith('cd')
  before=paper_revision(result['path']) if cd_paper else None
  printed_face=paper_format if paper_format in ('cd-maxi','cd-cardsleeve') else ''
  scans=result.get('scans') or []
  dpi=result.get('dpi')
  rectification=None
  try:
   trimmed_edge=result.get('paper_source_card_edge') if straight_card else None
   if paper_format=='vinyl' and part=='insert' and len(scans)>1:
    cv2.setRNGSeed(1)
   rectification=((result.get('paper_border_audit') or {}).get('rectification')
                  if paper_format=='vinyl' and part=='insert' else None)
   if rectification:
    # A rectified page has a nonlinear map; never remeasure or repair it
    # using the original homographies as though it were still a flat crop.
    from scan_booklet_rectify import verify_rectified_booklet
    previous=result['paper_border_audit']
    review=verify_rectified_booklet(result['path'],scans,rectification,float(dpi or 0.)/25.4)
    if review['status']=='verified':
     for key in ('repaired','size_mm'):
      if key in previous:review[key]=previous[key]
   else:
    review=verify_and_repair(result['path'],scans,dpi,straight_card=straight_card,flat_cd=flat_cd,
                             trimmed_edge=trimmed_edge,printed_face=printed_face,front=part=='front',
                             card_back=straight_card and part=='back',
                             loose_sheet=bool(printed_face and part.startswith('booklet_')),**options)
  except (OSError,ValueError,MemoryError,cv2.error) as error:
   review=dict(status='unmeasured',reason='the raw-scan comparison could not be completed')
   emit('log',message=f'{part}: source border check failed: {error}')
  booklet_stitch=result.pop('booklet_stitch_check',None)
  if (paper_format=='vinyl' and part=='insert' and not rectification and not excluded
      and allow_repair and review['status']!='verified'):
   from scan_vinyl_booklet import verify_booklet_gaps
   try:
    review=verify_booklet_gaps(result['path'],scans,dpi,review,
                              source_frames=result.get('booklet_source_frames'),stitch=booklet_stitch)
   except (OSError,ValueError,MemoryError,numpy.linalg.LinAlgError,cv2.error) as error:
    emit('log',message=f'{part}: additional booklet edge check unavailable: {error}')
   source_frames=review.pop('booklet_source_frames',None)
   if source_frames:
    result['booklet_source_frames']=source_frames
  if printed_face and allow_repair and review['status']!='verified':
   try:
    review=recover_reported_print(result['path'],scans,dpi,review,excluded=excluded,printed_face=printed_face,
                                  card_back=straight_card and part=='back',trimmed_edge=trimmed_edge)
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    emit('log',message=f'{part}: measured print recovery unavailable: {error}')
  if straight_card and allow_repair:
   try:
    review=repair_confirmed_card_step(result['path'],scans,dpi,review,excluded=excluded,card_back=part=='back')
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    emit('log',message=f'{part}: straight paper edge check unavailable: {error}')
  margin={}
  if check_text:
   emit('status',message=f'{part}: measuring printed text beside the cut…')
   try:
    margin=verify_text_margin(result['path'],scans,dpi,**options,maxi=printed_face=='cd-maxi',card_back=(
        straight_card and part=='back' and (trimmed_edge or {}).get('side')!='bottom'))
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    margin=dict(status='unmeasured',findings=[],reason=str(error))
    emit('log',message=f'{part}: printed margin check failed: {error}')
  if straight_card and part=='back' and allow_repair:
   from scan_card_print_recovery import repair_verified_back_margin, trim_layered_card_lip
   from scan_card_shadow_edge import trim_card_shadow
   try:
    audited=margin.get('border_after',review)
    protected=tuple({item['side'] for item in margin.get('findings',())})
    audited=repair_verified_back_margin(Path(result['path']),scans,dpi,audited,
                                        excluded=(*excluded,*protected,(trimmed_edge or {}).get('side')))
    audited=trim_layered_card_lip(Path(result['path']),scans,dpi,audited,
                                 excluded=(*excluded,*protected,(trimmed_edge or {}).get('side')))
    audited=trim_card_shadow(Path(result['path']),scans,dpi,audited,
                             excluded=(*excluded,(trimmed_edge or {}).get('side')))
    if 'border_after' in margin:margin['border_after']=audited
    else:review=audited
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    emit('log',message=f'{part}: source shadow check unavailable: {error}')
  if printed_face:
   from scan_paper_face_confirmation import confirm_reported_paper_edges
   try:
    confirmation=dict(card=straight_card,folded_edge=(trimmed_edge or {}).get('side'),
                      maxi=printed_face=='cd-maxi' and part in ('front','insert'),
                      card_back=straight_card and part=='back')
    if margin.get('repaired'):
     margin['border_after']=confirm_reported_paper_edges(result['path'],scans,dpi,margin['border_after'],
                                                        **confirmation)
    else:
     review=confirm_reported_paper_edges(result['path'],scans,dpi,review,**confirmation)
    if straight_card and allow_repair and part in ('front','back'):
     from scan_card_print_band import check_remaining
     current=margin.get('border_after',review)
     checked=check_remaining(result['path'],scans,dpi,current,(*excluded,confirmation['folded_edge']),
                             can_extend=not margin.get('repaired') and margin.get('status')=='checked'
                                        and not margin.get('unread_rotations'))
     if (checked.get('status')!='verified' and margin.get('status')=='checked'
         and not margin.get('unread_rotations') and not margin.get('repaired')):
      from scan_card_transition import finish_card
      checked=finish_card(result['path'],scans,dpi,checked,(*excluded,confirmation['folded_edge']),
                          back=part=='back')
     if (part=='back' and not margin.get('repaired') and not margin.get('unread_rotations')
         and not margin.get('reason') and checked.get('status')=='unmeasured'):
      from scan_card_text_edge import recheck_lower_type
      checked=recheck_lower_type(result['path'],scans,dpi,checked,margin.get('findings',()),
                                 (*excluded,confirmation['folded_edge']))
     if margin.get('repaired'):margin['border_after']=checked
     else:review=checked
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    emit('log',message=f'{part}: additional source edge check failed: {error}')
  current=margin.get('border_after',review)
  if cd_paper and (paper_revision(result['path'])!=before or margin.get('repaired')
                   or current.get('repaired') or current.get('card_shadow_repair')):
   final_version=paper_revision(result['path'])
   emit('status',message=f'{part}: rechecking all edges and text on the corrected PNG…')
   try:
    final,letters=remeasure_cd_paper(result['path'],scans,dpi,current,card=straight_card,part=part,
                                   printed_face=printed_face,folded=(trimmed_edge or {}).get('side'),
                                   excluded=excluded,check_text=check_text)
    if (margin.get('findings') and letters.get('status')=='unmeasured'
        and not letters.get('reason')):
     letters['reason']='previously detected edge lettering could not be read again'
    if final_version is None or paper_revision(result['path'])!=final_version:
     raise OSError('saved PNG missing or changed during review')
   except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError) as error:
    final=dict(status='unmeasured',reason='corrected PNG could not be verified')
    letters=dict(status='unmeasured',reason=str(error),findings=[]) if check_text else {}
    emit('log',message=f'{part}: final PNG check failed: {error}')
   for key in ('repaired','size_mm','card_shadow_repair','notch_repair'):
    if key in current:final[key]=current[key]
   final['saved_png_recheck']=True
   if margin.get('repaired'):
    letters.update(repaired=margin['repaired'],size_mm=margin['size_mm'],border_after=final)
   else:review=final
   margin=letters
   current=final
  if (straight_card and paper_format=='cd-cardsleeve' and part in ('front','back')
       and check_text and current.get('saved_png_recheck')):
   from scan_card_final_evidence import confirm_saved_card
   try:
    current,margin=confirm_saved_card(result['path'],scans,dpi,current,margin,
                                      (*excluded,(trimmed_edge or {}).get('side')))
    if margin.get('repaired'):margin['border_after']=current
    else:review=current
   except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError) as error:
    emit('log',message=f'{part}: card boundary evidence unavailable: {error}')
  if (straight_card and part=='back' and current.get('status')=='verified' and margin.get('findings')
        and not margin.get('unread_rotations') and not margin.get('reason')):
   from scan_card_text_edge import intact_lower_type, intact_corner_type
   try:
    gaps=intact_lower_type(result['path'],scans,dpi,margin['findings'])
    if gaps:
     for mark,gap in zip(margin['findings'],gaps):
      mark['verified_ink_clearance_px']=gap
    elif current.get('saved_png_recheck'):
     corner=intact_corner_type(result['path'],scans,dpi,margin['findings'])
     if corner:margin['verified_terminal_stroke']=corner
   except (OSError,ValueError,MemoryError,cv2.error) as error:
    emit('log',message=f'{part}: lettering check unavailable: {error}')
 finally:
  cv2.setNumThreads(thread_count)
  emit('partFinished',partID=part_id)
 initial_repair=review.get('repaired')
 if margin.get('repaired'):
  review=margin.pop('border_after')
  result['size_mm']=margin['size_mm']
  note='retained more source paper beside confirmed printed text'
  result['applied']='; '.join(filter(None,(result.get('applied'),note)))
  emit('log',message=f'{part}: {note}')
  if initial_repair:
   later_repairs=review.get('repaired',())
   review['repaired']=[*initial_repair,*(item for item in later_repairs if item not in initial_repair)]
   review.setdefault('size_mm',margin['size_mm'])
 result['paper_border_audit']=review
 if margin:result['paper_text_audit']=margin
 if review.get('repaired'):
  result['size_mm']=review['size_mm']
  note='corrected the cut against the raw scan and checked it again'
  result['applied']='; '.join(filter(None,(result.get('applied'),note)))
  emit('log',message=f'{part}: {note}')
 dpi=dpi or 0
 margin_issues=[]
 if check_text and (margin.get('reason') or margin.get('unread_rotations')
       or (margin.get('status')=='unmeasured' and 'recognized_export_regions' not in margin)):
  margin_issues.append('Printed margin check incomplete. Retry text recognition.')
 margin_notes=[]
 border_notes={
  'shadow and panel transition':'The {side} cut follows the printed panel beside a dark scanner shadow.',
  'printed raster at scanner shadow':'The print texture confirms the {side} edge through the scanner shadow.',
  'mixed print and shadow transition':'The {side} edge follows the measured change from shadow to print.',
  'opposite print transitions at a fold':'The {side} fold was confirmed across light and dark print.',
  'card texture beside coloured backing':'The print texture in the scan confirms the {side} edge beside the backing.',
  'visible panel at the fold':'The {side} cut follows the visible panel at the fold.',
  'printed face beyond scanner shadow':'The printed face at the {side} cut was confirmed through scanner shadow.',
  'straight sheet edge confirmed in the scan':'The straight {side} paper edge was confirmed in the source scan.',
  'straight booklet edge confirmed in the original partial scans':'The original partial scans confirm the straight {side} booklet edge.',
  'booklet margin confirmed as unprinted paper in the TIFF':'The {side} cut only trims an unprinted margin, confirmed in the TIFF.',
  'booklet cut confirmed just inside the original paper edge':'The TIFF confirms that the {side} cut follows the paper face.',
  'source print reaches the booklet cut':'The TIFF shows the printed surface at the {side} cut.',
  'booklet printed raster measured at the finished cut':'The TIFF confirms that the printed raster reaches the finished {side} cut.',
  'original printed raster visible in the first retained pixels':'The first retained {side} pixels show the original printed raster.',
  'booklet ink and blank margin both confirmed in the TIFF':'The TIFF confirms both the printed section and the blank margin along the {side} cut.',
  'booklet paper face and printed margin confirmed in the TIFFs':'The original scans confirm the paper face and printed margin at the {side} cut.',
  'measured booklet trim lies within half a millimetre of the paper edge':'The {side} cut is within the measured paper margin.',
  'unshadowed TIFF confirms the printed margin at the booklet cut':'An original scan without a shadow confirms the printed margin at the {side} cut.',
  'native print trace confirms the booklet cut is inside the paper margin':'The original print texture confirms the {side} cut.',
  'matched TIFF shows an unprinted white margin between measured edge sections':'The TIFF confirms an unprinted white margin at the {side} cut.',
  'original scans confirm an unprinted booklet fold beside the cut':'The original scan confirms an unprinted booklet fold beside the {side} cut.',
  'minute measured booklet corner within the cut tolerance':'The source scan confirms a minute corner mark within tolerance on the {side} edge.',
  'overlapping TIFF confirms the booklet edge without the cast shadow':'The overlapping scan confirms the {side} booklet edge in a clear view of the paper.',
  'lit white backing bounds the booklet print at the cut':'The original scan confirms the {side} booklet cut where the print meets the white scanner backing.',
  'the TIFF shows only unprinted booklet stock under the shadow':'The original scan confirms a plain paper margin in the shadow along the {side} cut.',
  'the raw scan confirms the booklet cut at the upper leaf':'The original scan confirms the {side} cut against the edge of the upper booklet page.',
  'the original print dots identify the booklet face past the scanner shadow':'The original print dots confirm the {side} booklet edge through the scan shadow.',
  'the light corner is textured paper fibre in the original TIFF':'The light corner at the {side} edge is paper wear visible in the original scan.',
  'blank booklet margin corroborated on both sides of a short gap':'The {side} margin is blank around a short interruption in the source measurement.',
  'card edge confirmed beside scanner shadow':'The straight {side} cut was confirmed beside the measured scanner shadow.',
  'card edge confirmed by the paper face':'The source scan confirms the paper face at the {side} cut.',
  'card edge confirmed by the outline and paper colour':'The paper outline and colour confirm the {side} cut.',
  'pale frontmost fold confirmed in the scan':'The {side} cut follows the measured frontmost panel at the fold.',
  'pale paper confirmed inside the measured outline':'The pale paper beside the {side} cut was confirmed from the measured outline.',
  'print edge confirmed inside the measured scanner shadow':'The {side} cut follows the printed paper inside the measured scanner shadow.',
  'paper face and print confirmed after correction':'The {side} cut was confirmed from the measured paper face and printed texture.',
  'short paper section confirmed by print texture and both flanks':'The source scan confirms the {side} cut where the print meets the scanner shadow.',
  'fold confirmed by two source print profiles':'The {side} cut follows the printed panel measured at the fold.',
  'printed panel in front of a measured fold':'The {side} cut follows the visible printed panel at the fold.',
 }
 disputed=set()
 if paper_format=='vinyl' and part=='insert':
  # Verified spans may coexist with a conflict farther along the same edge.
  # Do not present a partial confirmation as a verdict on that whole side.
  disputed={entry['side'] for key in ('findings','unmeasured')
            for entry in review.get(key,[]) if not entry.get('within_tolerance')}
  if result.get('message'):
   # Remove only our own earlier edge summaries on a resumed page.
   message=result['message']
   for template in border_notes.values():
    for side in ('top','right','bottom','left'):
     note=template.format(side=side)
     if note in message:
      message=' '.join(s.strip() for s in message.split(note) if s.strip())
   result['message']=message
 confirmed_notes=dict.fromkeys(border_notes[item['basis']].format(side=item['side'])
                               for item in review.get('confirmed_sections',[])
                               if item['basis'] in border_notes and item['side'] not in disputed)
 if shadow:=review.get('card_shadow_repair'):
  note=f"Removed a measured scanner shadow at the {shadow['side']} edge."
  confirmed_notes[note]=None
 for item in margin.get('findings',[]):
  side=item['side'];a,b=item['span_px']
  measure=f'{a*25.4/dpi:.1f}–{b*25.4/dpi:.1f} mm' if dpi else f'{a}–{b} px'
  start='left' if side in ('top','bottom') else 'top'
  gap=item['gap_mm']
  clearance=f'{gap:.2f} mm' if round(gap,2)<.30 else 'just under 0.30 mm'
  message=('printed characters may cross the cut' if item['kind']=='possible_clipped_print'
           else f'printed text has {clearance} clearance')
  detail=f'Printed margin check: {side}, {measure} from the {start}: {message}.'
  if straight_card and margin.get('verified_terminal_stroke') and review['status']=='verified':
   item['noted']=True
   if item is margin['findings'][0]:
    margin_notes.append('Text reaches the bottom-right corner. The last stroke is visible with a softened outer edge.')
  elif straight_card and item.get('verified_ink_clearance_px',0)>0 and review['status']=='verified':
   item['noted']=True
   if item is margin['findings'][0]:
    clearance_px=min(mark['verified_ink_clearance_px'] for mark in margin['findings'])
    margin_notes.append(f"Text is close to the {side} edge. The scan confirms intact lettering (minimum clearance {clearance_px} px).")
  elif (printed_face and verified_tight_margin(item,dpi)
      and (review['status']=='verified' or item.get('source_glyphs_verified'))):
   item['noted']=True
   margin_notes.append(f'{detail} The same text is intact in the original scan.')
  else:
   margin_issues.append(detail)
 if confirmed_notes or margin_notes:
  result['message']=' '.join(filter(None,[result.get('message'),*confirmed_notes,*margin_notes[:8]]))
 if margin_notes:
  if not margin_issues:margin['status']='noted'
 if paper_format=='vinyl' and part=='insert':
  old=result.get('why') or []
  current=[why for why in old if not why.startswith('Source border check: ')]
  if len(current)!=len(old):
   result['why']=current
   if review['status']=='verified' and not current and not margin_issues and result.get('verdict')=='DOUBT':
    result['verdict']='GOOD'
    result['choices']=[c for c in result.get('choices',[]) if c!='keep']
 if review['status']=='verified' and not margin_issues:
  return
 reasons=result.setdefault('why',[])
 reasons.extend(margin_issues[:8])
 for key, wording in (('findings',{'retained_backing':'scan background remains',
                                  'missing_paper':'the cut may omit paper',
                                  'rounded_notch':'the cut rounds this notch more than the paper does'}),
                      ('unmeasured',{})):
  for item in review.get(key,[])[:8]:
   if item.get('within_tolerance'):continue
   side=item['side'];a,b=item['span_px']
   if side in ('bottom','left'):
    last=review['side_lengths'][side]-1
    a,b=last-b,last-a
   measure=f'{a*25.4/dpi:.1f}–{b*25.4/dpi:.1f} mm' if dpi else f'{a}–{b} px'
   start='left' if side in ('top','bottom') else 'top'
   state=wording.get(item.get('kind'),'paper edge could not be confirmed')
   reasons.append(f'Source border check: {side}, {measure} from the {start}: {state}.')
 if review.get('reason'):
  reasons.append(f"Source border check: {review['reason']}.")
 result['verdict']='DOUBT'
 if 'keep' not in result.get('choices',[]):result.setdefault('choices',[]).insert(0,'keep')


def verify_vinyl_jacket(result):
 if result.get('crop_backend')!='opencv_vinyl_jacket' or len(result.get('scans') or [])<2:return
 from scan_vinyl_overlap import recover_jacket_overlaps
 part=result['part']
 part_id=f'paper-check-{uuid.uuid4().hex[:8]}'
 emit('partStarted',part=part,partID=part_id)
 emit('status',message=f'{part}: comparing the overlap at the jacket edge…')
 thread_count=cv2.getNumThreads()
 try:
  cv2.setNumThreads(2)
  repair='vinyl_overlap_audit' not in result
  if not repair:return
  coverage={}
  repairs=recover_jacket_overlaps(result['path'],result['scans'],result['dpi'],coverage=coverage)
  result['vinyl_overlap_coverage']=coverage
  if coverage.get('read',0)<len(result['scans']) or coverage.get('registered',0)<2:
   raise ValueError('not enough readable, aligned source scans')
  result['vinyl_overlap_audit']=repairs
  if repairs:
   note='restored the jacket edge from agreeing original scans'
   if any(mark.get('method')=='straight shadow trim' for mark in repairs):
    from PIL import Image
    with Image.open(result['path']) as corrected:
     result.update(width=corrected.width,height=corrected.height,
                   size_mm=[round(n*25.4/result["dpi"],2) for n in corrected.size])
    note='trimmed a seam shadow along a plain jacket margin verified against the overlapping scan'
   result['applied']='; '.join(filter(None,(result.get('applied'),note)))
   emit('log',message=f'{part}: {note}')
 except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError) as error:
  message=f'Jacket edge overlap could not be verified: {error}'
  incomplete_check(result,message)
  emit('warning',message=f'{part}: {message}')
 finally:
  cv2.setNumThreads(thread_count)
  emit('partFinished',partID=part_id)


def check_saved_maxi(result):
 # A fitted silhouette is a crop proposal, not the physical boundary.
 # After repairs, measure the actual saved pixels against the original TIFF.
 from scan_maxi_final import audit_saved_cut
 previous=result.get('maxi_final_edge_audit',{})
 try:
  audit=audit_saved_cut(result['path'],result['scans'],result['dpi'])
 except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError,KeyError) as error:
  audit=dict(status='unmeasured',reason=str(error))
 result['maxi_before_repair']=previous
 result['maxi_final_edge_audit']=audit
 if audit['status']!='verified':
  incomplete_check(result,'Final maxi cut: '+audit.get('reason','the saved outline could not be confirmed.'))


def check_maxi_outline_if_missing(result):
 # Earlier reports and the broad, separate-panel check may lack the local
 # outline measurement. Only register the original TIFF if a cut is suspect.
 from PIL import Image
 from scan_maxi_final import probes, audit_final_png, record_audit
 previous=result.get('maxi_final_edge_audit') or {}
 if previous.get('candidate_steps') is not None or previous.get('steps'):return
 try:
  with Image.open(result['path']) as image:
   if 'A' not in image.getbands():return
   samples=probes(numpy.asarray(image.getchannel('A')),result['dpi']/25.4)
   if not any(s['jump'] for s in samples):return
  audit=audit_final_png(result['path'],result['scans'],result['dpi'])
 except (OSError,ValueError,MemoryError,cv2.error,numpy.linalg.LinAlgError,KeyError) as error:
  incomplete_check(result,'Final maxi outline: '+str(error))
  return
 result.setdefault('choices',[])
 result.setdefault('why',[])
 record_audit(result,audit,keep=False)
 if previous:
  previous['steps']=audit
  if audit['status']=='contradicted':previous['status']='contradicted'
  result['maxi_final_edge_audit']=previous


def panel_for_review(result,panel):
 # A resumed panel already has its own verdict and reasons. Isolate
 # its mutable lists from both the parent and the neighbouring panel.
 item={**result,**panel}
 for key in ('why','choices'):
  item[key]=list(item.get(key) or [])
 return item


def verify_source_result(result, fmt):
 if STOPPED.is_set():return
 if result['part'] in CD_DISC_PARTS:
  if waits_for_disc_check(result):verify_disc_file(result)
  if result.get('path') and result.get('verdict') in ('GOOD','DOUBT'):verify_cd_opening(result)
  return
 if not waits_for_paper_check(result):return
 if fmt=='vinyl' and result['part'] in ('front','back') and not result.get('panels'):
  # The jacket crop evaluates its physical edges before export. Recover
  # agreeing overlap pixels without imposing a second cut on the corners.
  verify_vinyl_jacket(result)
  return
 if result.get('panels'):
  for panel in result['panels']:
   item=panel_for_review(result,panel)
   verify_paper_file(item,excluded=panel.get('paper_internal_edges',()),allow_repair=False,
                     check_text=fmt.startswith('cd'),paper_format=fmt)
   for key in ('verdict','why','choices','message','paper_border_audit','paper_text_audit'):
    if key in item:panel[key]=item[key]
  if any(panel['verdict']=='DOUBT' for panel in result['panels']):result['verdict']='DOUBT'
 else:
  flat_cd=(fmt in ('cd','cd-slimjewel') and result['part'] in ('front','back')
           and not result.get('maxi_final_edge_audit'))
  booklet_work=result.pop('booklet_stitch_work',None)
  try:
   verify_paper_file(result,allow_repair=(result.get('decision') or {}).get('crop')!='square',
                     check_text=fmt.startswith('cd'),straight_card=fmt=='cd-cardsleeve',flat_cd=flat_cd,paper_format=fmt)
   if fmt=='cd-maxi' and result['part'] in ('front','insert','inside','inside_01','inside_02'):
    border=result.get('paper_border_audit') or {}
    if border.get('saved_png_recheck') or border.get('repaired') or (result.get('paper_text_audit') or {}).get('repaired'):
     check_saved_maxi(result)
    else:
     check_maxi_outline_if_missing(result)
  finally:
   if booklet_work:
    result.pop('booklet_stitch_check',None)
    shutil.rmtree(booklet_work,ignore_errors=True)


def paper_files(result):
 return [dict(facts_file(result),**panel) for panel in result['panels']] if result.get('panels') else [facts_file(result)]


def send_final_changes(files):
 """Final Check and the processing report must describe the same outputs."""
 changed=[file for file in files if JOB_OUTPUTS.get(file['path'])!=file]
 if changed:emit('outputs',files=changed)


def cd_tesseract_available():
 return (TOOLS/'sleeve_ocr_vision').is_file() and text_runtime.available()


def facts_part(req,part,files,output,work,decision=None,fmt='',release_dpi=0.0,target=None,occurrence=1,label_enlarged_mm=0.0,spindle_scans=(),parent_spindle=None,rim_enlarged=False):
 """One part through the facts route (scan_facts_route.py); returns the result."""
 route=Path(tool('scan_facts_route.py',req))
 cmd=[sys.executable,str(route),'--part',part,'--out',str(output),'--work',str(work),*files]
 keep_booklet=(route.name=='scan_facts_route.py' and fmt=='vinyl' and part=='insert' and len(files)>1)
 if keep_booklet:cmd+=['--keep-booklet-stitch']
 if req.get('discogs'):cmd+=['--discogs',release_url(req['discogs'])]
 if route.name=='scan_cd_route.py':
  reference = req.get('processDisc') if part in CD_DISC_PARTS else None
  if part in ('front', 'outside', 'slipcasefront', 'sticker'):
   reference = req.get('processCover')
  if reference:cmd+=['--local-photo',cd_readable([reference])[reference]]
  if part=='back' and fmt in ('cd-digipak','cd-digisleeve') and req.get('digipakFront'):
   front=req['digipakFront']
   cmd+=['--paired-digipak-front',cd_readable([front])[front]]
 if not req.get('useNames',True):cmd+=['--own-names']
 if req.get('variant'):cmd+=['--variant',req['variant']]
 if decision is not None:cmd+=['--decision',json.dumps(decision)]
 if str(req.get('year') or '').strip().isdigit():cmd+=['--year',str(req['year']).strip()]
 if fmt:cmd+=['--format',fmt]
 packaging=''
 if route.name=='scan_facts_route.py' and fmt in ('','vinyl') and part in ('front','back'):
  packaging=release_packaging(req)
  if packaging:cmd+=['--packaging',packaging]
 if release_dpi:cmd+=['--release-dpi',str(release_dpi)]
 if target:cmd+=['--target',str(target)]
 if not target and (occurrence>1 or (part=='sticker' and route.name=='scan_cd_route.py')):cmd+=['--occurrence',str(occurrence)]
 if label_enlarged_mm:cmd+=['--label-enlarged-mm',str(label_enlarged_mm)]
 if spindle_scans:cmd+=['--spindle-scans',*spindle_scans]
 if rim_enlarged:cmd+=['--label-rim-only']
 if parent_spindle:cmd+=['--parent-spindle',json.dumps(parent_spindle)]
 if req.get('seamLevel'):cmd+=['--seam-level']
 if req.get('levelVinyl'):cmd+=['--level-vinyl']
 if part=='front':
  import scan_window_detail
  detail=req.get('windowDetail') or scan_window_detail.remembered_detail(files)
  if detail:cmd+=['--window-detail',str(detail)]
 if STOPPED.is_set():return {'part':part,'scans':files,'verdict':'FAILED','why':['stopped by you']}
 work.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ)
 if route.name=='scan_cd_route.py':
  env['SLEEVE_CD_OCR_JOB']=str(work.parent)
 if route.name=='scan_cd_route.py' and part in CD_DISC_PARTS and cd_tesseract_available():
  env['SLEEVE_CD_TESSERACT']='1'
 else:
  env.pop('SLEEVE_CD_TESSERACT',None)
 if route.name=='scan_facts_route.py' and fmt=='vinyl' and part.startswith(('side','label')) and cd_tesseract_available():
  env['SLEEVE_RECORD_TESSERACT']='1'
 else:
  env.pop('SLEEVE_RECORD_TESSERACT',None)
 if req.get('labelExpandMM') == 1 and fmt=='vinyl' and part.startswith('side'):
  env['SLEEVE_LABEL_EXPAND_MM']='1'
 else:
  env.pop('SLEEVE_LABEL_EXPAND_MM',None)
 vinyl_read=fmt=='vinyl' or (not fmt and part.startswith(('side','label')))
 if vinyl_read:
  env['SLEEVE_VINYL_READ_DIR']=str(work.resolve())
  env.setdefault('SLEEVE_SEAM_DIAGNOSTICS_DIR',str((output/'Seam checks').resolve()))
 process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True,env=env)
 OCR_CHILDREN.add(process)
 if STOPPED.is_set():                                       # stopped while this part was just starting
  with contextlib.suppress(ProcessLookupError,PermissionError):os.killpg(process.pid,signal.SIGTERM)
 err_lines=[]
 def read_err():
  # show step by step what happens (SLEEVE_STEP lines of the route)
  for line in process.stderr:
   if line.startswith('SLEEVE_STEP '):
    emit('status',message=f'{part}: {line[12:].strip()}…')
   else:err_lines.append(line)
 reader=threading.Thread(target=read_err,daemon=True);reader.start()
 limit=part_time_limit(files);timed_out=threading.Event()
 def stop():
  timed_out.set()
  try:os.killpg(process.pid,signal.SIGKILL)               # the part and everything it started
  except (ProcessLookupError,PermissionError):pass
 timer=threading.Timer(limit,stop);timer.daemon=True;timer.start()
 preserve_work=False
 try:
  out=process.stdout.read();process.wait();reader.join(10)
  if timed_out.is_set():
   return {'part':part,'scans':files,'verdict':'FAILED','why':[f'stopped after {limit/60:.0f} minutes without a result (it hung). The other parts went on; process this part again.']}
  err=''.join(err_lines)
  for line in err.splitlines()[-5:]:emit('log',message=line)
  try:result=json.loads(out.strip().splitlines()[-1])
  except (ValueError,IndexError):return {'part':part,'scans':files,'verdict':'FAILED','why':[err.strip().splitlines()[-1] if err.strip() else 'no result']}
  if fmt=='vinyl' and part=='insert':result['occurrence']=occurrence
  if vinyl_read:
   if (work/'ocr-fallback').exists():
    result.pop('ocr_fast_only',None)
    result['ocr_fallback']='Tesseract' if (work/'ocr-used-local').exists() else 'unavailable'
    if result['ocr_fallback']=='Tesseract':
     result['applied']=' '.join(filter(None,[result.get('applied'),'Local Tesseract used for text recognition.']))
   reading=(result.get('upright') or {}) if part=='insert' else {}
   evidence=(reading.get('read_upright') or []) if reading.get('verdict')=='GOOD' else []
   if 'two booklet text regions' in evidence:
    emit('log',message='Booklet orientation confirmed by two independent text regions.')
   elif (work/'ocr-expired').exists() or (work/'ocr-failed').exists() or (work/'ocr-booklet-incomplete').exists():
    reason='Text recognition time limit reached.' if (work/'ocr-expired').exists() else 'Local text reader unavailable.'
    if (work/'ocr-booklet-incomplete').exists():reason='Booklet text reading was interrupted.'
    result['ocr_incomplete']=reason
    if evidence==['verified booklet margin credit']:
     emit('log',message=f'Full-page reading interrupted. Booklet orientation confirmed by the printed margin credit. ({reason})')
    else:
     emit('warning',message=f'{part}: {reason}')
    if result.get('path') and part.startswith(('side','label')) and not decision:
     incomplete_check(result,'which way is up: '+reason)
  stitch=result.get('booklet_stitch_check') if keep_booklet else None
  if stitch and waits_for_paper_check(result) and Path(stitch['path']).is_file():
   atexit.register(shutil.rmtree,work,ignore_errors=True)
   result['booklet_stitch_work']=str(work)
   preserve_work=True
  elif stitch:
   result.pop('booklet_stitch_check',None)
 finally:
  timer.cancel();OCR_CHILDREN.discard(process)
  if not preserve_work:shutil.rmtree(work,ignore_errors=True)
 if packaging and isinstance(result,dict):result['packaging']=packaging
 # Sleeve 0.5.52: a stitched or marked file (EXIF Software: PTGui, Microsoft ICE, ...) is not a scan; a part that
 # contains one is never simply GOOD (For Bitter Or Worse 2009 side A: watermark 'www.ptgui.com' got GOOD).
 sys.path.insert(0,str(TOOLS));import scan_dpi
 made=[(f,scan_dpi.derived_by(f)) for f in files];made=[(f,d) for f,d in made if d]
 if made and isinstance(result,dict):
  result.setdefault('why',[]).extend(f'{os.path.basename(f)} is not a scan: made by {d} (it puts scans together or marks them; it can carry a watermark)' for f,d in made)
  if result.get('verdict')=='GOOD':result['verdict']='DOUBT'
 return result

VERDICT_WORDS={'GOOD':'good','DOUBT':'in doubt','FAILED':'not made'}
def verdict_word(result):return VERDICT_WORDS.get(result.get('verdict'),str(result.get('verdict')))

def facts_file(result):
 facts={'path':result.get('path',''),'source':(result.get('scans') or [''])[0],'partial':False,'part':result.get('part','unknown'),
         'verdict':result.get('verdict'),'why':result.get('why',[]),'choices':result.get('choices',[]),'scans':result.get('scans',[]),
         'message':result.get('message'),'applied':result.get('applied'),'seamDetails':result.get('seamDetails'),
         'upright':result.get('upright'),'assignmentEvidence':result.get('assignmentEvidence')}
 facts['namesApplied']=bool(result.get('namesApplied'))
 if result.get('part')=='insert' and result.get('occurrence'):facts['occurrence']=result['occurrence']
 if 'maxi_final_edge_audit' in result:facts['maxi_final_edge_audit']=result['maxi_final_edge_audit']
 if 'paper_border_audit' in result:facts['paper_border_audit']=result['paper_border_audit']
 if 'paper_text_audit' in result:facts['paper_text_audit']=result['paper_text_audit']
 if 'printed_rim_audit' in result:facts['printed_rim_audit']=result['printed_rim_audit']
 if 'cd_spindle_check' in result:facts['cd_spindle_check']=result['cd_spindle_check']
 return facts

def warm_up_text_recognition(work):
 """Let macOS prepare its accurate text model in the background (about 1 minute the first time) while stitching and
 cutting run. If that works, the route may use it again."""
 lock=threading.Lock()
 stopped=threading.Event()
 process=None
 def stop():
  stopped.set()
  with lock:
   if process is not None and process.poll() is None:
    with contextlib.suppress(ProcessLookupError):os.killpg(process.pid,signal.SIGKILL)
  if process is not None:
   with contextlib.suppress(subprocess.TimeoutExpired):process.wait(timeout=2)
 def run():
  nonlocal process
  try:
   import numpy as np,cv2
   img=np.full((80,400,3),255,np.uint8);cv2.putText(img,'Sleeve warm up',(10,55),0,1.2,(0,0,0),2)
   p=work/'warmup.png';cv2.imwrite(str(p),img)
   import scan_upright as U
   with U.preparing():                                       # parts that need accurate reading meanwhile wait for this
    with lock:
     if stopped.is_set() or STOPPED.is_set():return
     process=subprocess.Popen([str(TOOLS/'sleeve_ocr'),str(p),'--boxes'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
     OCR_CHILDREN.add(process)
    try:
     if process.wait(timeout=U.PREPARE_WAIT)==0:
      with contextlib.suppress(OSError):os.remove(U.SLOW_FLAG)
    except subprocess.TimeoutExpired:
     stop()
     U.mark_accurate_slow()
    finally:OCR_CHILDREN.discard(process)
  except Exception:pass
  finally:atexit.unregister(stop)
 atexit.register(stop)
 threading.Thread(target=run,daemon=True).start()


def release_resolution(files):
 """Fact: same release, same scanner. The middle stored resolution of these scans (0 if none has one), and whether one
 of them has none."""
 sys.path.insert(0,str(TOOLS));import scan_dpi as SD
 dpis=[SD.read(f) for f in files];good=sorted(d for d in dpis if d)
 return (good[len(good)//2] if good else 0.0),any(not d for d in dpis)

def add_foldout_panels(req, layout, results):
 """Publish derived panels only when the release has no separate scans for them."""
 if not (req.get('discogs') or req.get('processCover')) or any(g['part'] in ('front','insert') for g in layout):
  return
 for result in results:
  audit=result.get('maxi_final_edge_audit',{})
  if result.get('part')!='outside' or 'foldout_measured' not in audit or not result.get('path'):
   continue
  split=None
  panels=[]
  if result.get('verdict')=='GOOD' and audit['foldout_measured'] and len(result.get('scans',[]))==1:
   import cv2, scan_cd, scan_foldout_panels
   try:
    if local_cover:=req.get('processCover'):
     cover=cv2.imread(cd_readable([local_cover])[local_cover],cv2.IMREAD_COLOR)
    else:
     cover=scan_cd.release_facts(release_url(req['discogs'])).get('cover')
    if cover is not None:
     split=scan_foldout_panels.measure(result['path'],result['scans'][0],cover,result['dpi'])
     if split:
      panels=scan_foldout_panels.export(result['path'],split)
   except (OSError,ValueError,cv2.error) as error:
    emit('log',message=f'Folded cover panel export unavailable: {error}')
  if panels:
   result['foldout_split']={'verdict':'GOOD',**split}
   result['panels']=[{'path':result['path'],'part':'outside'},*panels]
   emit('log',message='Fold measured in the raw scan. Separate front and insert exported beside the complete outside.')
   if split.get('insert_trim_px'):
    emit('log',message=f"Insert: removed {split['insert_trim_px']} px of fold highlight confirmed in the raw scan.")
   if 'insert_bottom_line' in split:
    emit('log',message='Insert: straightened the lower edge where the raw paper boundary continues across the step.')
   for panel in panels:
    is_left=(panel['part']=='front')==split['front_left']
    item=panel_for_review(result,panel)
    verify_paper_file(item,excluded=('right' if is_left else 'left',),allow_repair=False)
    for key in ('verdict','why','choices','paper_border_audit','paper_text_audit'):panel[key]=item[key]
    for reason in item['why']:emit('warning',message=f"{panel['part']}: {reason}")
   if any(panel['verdict']=='DOUBT' for panel in panels):
    result['foldout_split']['verdict']='DOUBT'
   emit('outputs',files=[dict(facts_file(result),**panel) for panel in panels])
  else:
   result['foldout_split']={'verdict':'DOUBT'}
   if split is None:
    reason='Sleeve could not confirm the fold in the raw scan.'
   else:
    reason='Sleeve confirmed the fold but could not save both panels.'
   notice=f'Folded cover split: DOUBT. {reason} The complete outside is available.'
   result['message']=' '.join(filter(None,(result.get('message'),notice)))
   emit('warning',message=notice)
   emit('outputs',files=[facts_file(result)])


def facts_scan(req,rows,layout,work):
 """Facts route: every slot is one part; cut out and set upright by facts, good or doubt."""
 import concurrent.futures as CF
 by_path={r['path']:r for r in rows}
 from scan_checkpoint import ScanCheckpoint, recipe
 jobs=[];assignment={}
 by_group=req.get('slotReasons') or {}
 for group in layout:
  if group.get('part') not in PARTS:raise ValueError('Give every slot its part (Front, Back, Side A …) before processing.')
  files=group['files']
  jobs.append((group['part'],files))
  matching=by_path.get(files[0],{}) if files else {}
  if matching.get('group') in by_group:
   assignment[tuple(files)]=str(by_group[matching['group']])
 fmt=release_format(req,[part for part,_ in jobs])
 if fmt=='vinyl':req=dict(req,format=fmt)
 if fmt!='vinyl' and not (all(part in CD_DISC_PARTS for part,_ in jobs) and cd_tesseract_available()):
  warm_up_text_recognition(work)
 # Fact (Discogs): which record sides the release has (tracklist A1, B1 …). If a side is missing in your slots, report
 # it; guess nothing.
 missing=[]
 if req.get('discogs'):
  try:
   import scan_name as N
   m=re.search(r'/(release|master)/(\d+)',release_url(req['discogs']))
   r=N.get('https://api.discogs.com/'+('masters' if m[1]=='master' else 'releases')+'/'+m[2])
   if m[1]=='master':r=N.get('https://api.discogs.com/releases/'+str(r['main_release']))
   if any((f.get('name') or '').lower()=='vinyl' for f in r.get('formats',[])):
    sides={t['position'][0].lower() for t in r.get('tracklist',[]) if t.get('position') and t['position'][0].isalpha()}
    have={part[4:] for part,_ in jobs if part.startswith('side')}
    missing=sorted(sides-have)
    if missing:emit('warning',message='Discogs lists side '+', '.join(x.upper() for x in sorted(sides))+'; no slot for side '+', '.join(x.upper() for x in missing)+'.')
  except Exception as e:emit('log',message=f'Sides not checked against Discogs: {e}')
 # sleeves and sheets first: on those Sleeve measures the light pattern of the glass, which the records use afterwards
 jobs.sort(key=lambda j:j[0].startswith(('side','cd')))
 fronts=[files[0] for part,files in jobs if part=='front' and len(files)==1]
 if len(fronts)==1:
  req=dict(req,digipakFront=fronts[0])
 output=job_folder(req,'Scans')
 checkpoint=ScanCheckpoint(output,recipe(req,jobs))
 # The number belongs to the slot, regardless of worker or recovery order.
 occ={};seen={}
 for i,(part,_) in enumerate(jobs):seen[part]=seen.get(part,0)+1;occ[i]=seen[part]
 def is_page(result):
  return fmt=='vinyl' and result.get('part')=='insert'
 def save_part(index,result):
  if is_page(result):
   result['occurrence']=occ[index]
   # Check while the stitch is available. The next page may need all of
   # its temporary space, and an interruption must not discard this page.
   if waits_for_source_check(result):
    verify_source_result(result,fmt)
    checked_pages.add(id(result))
  try:checkpoint.save(index,result)
  except (OSError,ValueError) as error:emit('warning',message=f'{result["part"]}: could not save a resume checkpoint: {error}')

 reused=checkpoint.recover(req['resumeFrom'],jobs,lambda message:emit('log',message=message)) if req.get('resumeFrom') else {}
 emit('destination',path=str(output))
 if req.get('resumeFrom'):
  if reused:emit('log',message=f'Resuming with {len(reused)} saved scan parts.')
  else:emit('warning',message='No compatible saved scan parts were found. Processing this scan set from the start.')
 part_names=[part for part,_ in jobs]
 # A/B and C/D can exchange names and sources. Publish those files only
 # once the label readings have been reconciled, including recovered parts.
 defer_sides=fmt=='vinyl' and sum(part in OTHER_SIDE for part in part_names)>1
 def waits_for_sides(r):
  return defer_sides and r.get('part') in OTHER_SIDE
 paired=part_names.count('front')==1 and part_names.count('insert')==1
 def waits_for_fold(r):
  return paired and r.get('part') in ('front','insert') and any(
    note.get('kind')=='panel_fold' and note.get('status')=='unmeasured' for note in r.get('maxi_source_geometry',[]))
 checked_pages={id(reused[i]) for i in checkpoint.verified_pages if i in reused}
 done=len(reused);results=list(reused.values())
 for index,result in reused.items():
  evidence=assignment.get(tuple(result.get('scans') or []))
  if evidence:result['assignmentEvidence']=evidence
  else:result.pop('assignmentEvidence',None)
  if is_page(result):
   result['occurrence']=occ[index]
   continue
  if id(result) in checked_pages or not (waits_for_sides(result) or waits_for_fold(result) or waits_for_source_check(result)):
   emit('outputs',files=paper_files(result))
 emit('progress',fraction=done/len(jobs),index=None,total=len(jobs),phase='Processing parts',scope='preparation',completedParts=done,activeParts=min(2,len(jobs)-done))
 # 1200 dpi: one part at a time (memory and temporary disk space); otherwise two
 release_dpi,unknown=release_resolution([f for _,files in jobs for f in files])
 if unknown and release_dpi:emit('log',message=f'Some scans have no reliable resolution stored; using {release_dpi:.0f} dpi from the other scans of this release.')
 workers=1 if (release_dpi or 300)>=900 else 2
 with CF.ThreadPoolExecutor(max_workers=workers) as pool:
  run_format=fmt
  def completed_parts():
   # A page remains a full-size job until the source check frees its stitch.
   # Limit submissions as well as running threads while processing pages.
   todo=[i for i in range(len(jobs)) if i not in reused]
   limit=workers if fmt=='vinyl' and 'insert' in part_names else len(jobs)
   for start in range(0,len(todo),limit):
    futures={pool.submit(timed_facts_part,req,*jobs[i],output,work/f'part{i}-{uuid.uuid4().hex[:8]}',
                         None,fmt,release_dpi,None,occ[i]):i for i in todo[start:start+limit]}
    for future in CF.as_completed(futures):
     yield futures[future],future.result()
  for index,result in completed_parts():
   part,files=jobs[index]
   done+=1;results.append(result)
   if tuple(files) in assignment:result['assignmentEvidence']=assignment[tuple(files)]
   save_part(index,result)
   waiting=waits_for_fold(result) or (waits_for_source_check(result) and id(result) not in checked_pages)
   status='waiting for the raw-scan check' if waiting else verdict_word(result)
   if waits_for_sides(result):status='comparing side labels'
   emit('status',message=f'{part}: {status} ({done} of {len(jobs)})')
   if result.get('applied'):emit('log',message=f'{part}: {result["applied"]}')   # what was applied (such as light correction) in the log
   emit('progress',fraction=done/len(jobs),index=None,total=len(jobs),phase='Processing parts',scope='preparation',completedParts=done,activeParts=min(2,len(jobs)-done))
   if not is_page(result) and not waiting and not waits_for_sides(result):
    if result.get('path') or result.get('panels'):emit('outputs',files=paper_files(result))
    for why in result.get('why',[]):emit('warning',message=f'{part}: {why}')
 # a part that had too little memory during parallel processing (Deena & Jim white, inside: 'needs more memory than
 # was available beforehand'), now processed once more on its own
 for i_,r_ in enumerate(list(results)):
  if any('needs more memory than was available beforehand' in str(w) for w in (r_.get('why') or [])):
   part_=r_.get('part');files_=next((f for p,f in jobs if p==part_),None)
   if not files_:continue
   emit('status',message=f'{part_}: processing again on its own (not enough memory while processing two parts at once)')
   same_=[f for p,f in jobs if p==part_];k_=next((n for n,f in enumerate(same_,1) if f==(r_.get('scans') or files_)),1)
   again=timed_facts_part(req,part_,r_.get('scans') or files_,output,work/f'again-{uuid.uuid4().hex[:8]}',None,fmt,release_dpi,None,k_)
   results[results.index(r_)]=again
   saved_index=next((i for i,(p,f) in enumerate(jobs) if p==part_ and f==again.get('scans')),None)
   if saved_index is not None:
    if tuple(jobs[saved_index][1]) in assignment:again['assignmentEvidence']=assignment[tuple(jobs[saved_index][1])]
    save_part(saved_index,again)
   if not (is_page(again) or waits_for_sides(again) or waits_for_fold(again) or waits_for_source_check(again)):
    if again.get('path') or again.get('panels'):emit('outputs',files=paper_files(again))
    for why in again.get('why',[]):emit('warning',message=f'{part_}: {why}')
 # Final Check, the report and subsequent renaming must all see the same
 # page order, even when only some of the pages came from a checkpoint.
 if fmt=='vinyl':order_booklet_pages(results)
 pending=[r for r in results if waits_for_fold(r)]
 if pending:
  import cv2 as cv_fold
  from scan_maxi_shared_fold import reconcile
  pair=[r for r in results if r.get('part') in ('front','insert')]
  emit('status',message='Comparing the panel fold in the two raw scans…')
  try:reconcile(pair)
  except (OSError,ValueError,cv_fold.error) as error:emit('log',message=f'Shared panel fold could not be verified: {error}')
 for r in results:
  if is_page(r):
   if not r.get('path'):continue
   if id(r) not in checked_pages and waits_for_source_check(r):verify_source_result(r,fmt)
  elif waits_for_source_check(r) or r['part'] in CD_DISC_PARTS or any(r is item for item in pending):
   verify_source_result(r,fmt)
  else:continue
  final_files=paper_files(r)
  emit('outputs',files=final_files)
  if waits_for_source_check(r) or not is_page(r):
   emit('status',message=f"{r['part']}: {verdict_word(r)} after the raw-scan check")
  for item in final_files:
   for why in item['why']:emit('warning',message=f"{item['part']}: {why}")
 # The sides were sorted by scan order, but after processing each label reads another side and together exactly the
 # slots (Hotel New York 2022: slot A reads 'B', slot B reads 'A'; side B was scanned first). Fact: the side on the
 # label. Then swap the sides (files, parts, the scans for the separate label).
 if fmt=='vinyl':
  side_res={r.get('part'):r for r in results if re.fullmatch(r'side[abcd]',r.get('part') or '')}
  said={p:r.get('side_on_label') for p,r in side_res.items()}
  if len(side_res)>=2 and all(said.values()) and sorted('side'+v for v in said.values())==sorted(side_res) and any('side'+v!=p for p,v in said.items()):
   ren={p:'side'+v for p,v in said.items()}
   moves=[]
   for p,r in side_res.items():
    if ren[p]==p or not r.get('path'):continue
    old=Path(r['path'])
    other=side_res[ren[p]]
    if r.get('namesApplied') and other.get('namesApplied') and other.get('path'):
     new=Path(other['path'])  # A custom Discogs template can put the part anywhere.
    else:
     new=old.with_name(re.sub(r'_'+p+r'(?=(_\d+)?$)','_'+ren[p],old.stem)+old.suffix)
    tmp=old.with_name('.wissel-'+old.name);old.rename(tmp);moves.append((tmp,new,r))
   for tmp,new,r in moves:
    tmp.rename(new);r['path']=str(new)
   for p,r in side_res.items():
    if p!=ren[p]:
     reason=f'The label reads side {ren[p][-1].upper()}; the initial slot was side {p[-1].upper()}.'
     r['assignmentEvidence']=' '.join(filter(None,[r.get('assignmentEvidence'),reason]))
    r['part']=ren[p]
    r['why']=[w for w in (r.get('why') or []) if not w.startswith('the label says side')]
    if not r['why'] and r.get('verdict')=='DOUBT':r['verdict']='GOOD'
   jobs=[(ren.get(part,part),files_) for part,files_ in jobs]
   emit('log',message='sides swapped to what the labels read: '+', '.join(f'{p[-1].upper()} -> {ren[p][-1].upper()}' for p in sorted(ren) if ren[p]!=p))
  if defer_sides:
   sides=[facts_file(r) for r in side_res.values() if r.get('path')]
   if sides:emit('outputs',files=sides)
   for r in side_res.values():
    for why in r.get('why') or []:emit('warning',message=f"{r['part']}: {why}")
 # A scan explicitly marked as a label is also exported separately. Keep it
 # in the original side job so the sharp label pixels can still be used there.
 if fmt == 'vinyl':
  existing={r['part'] for r in results}
  picture_sides={r['part'] for r in results if r.get('picture_side')}
  for part,files_ in jobs:
   if part not in ('sidea','sideb','sidec','sided') or part in picture_sides:continue
   label='label'+part[-1]
   explicit=[f for f in files_ if re.search(r'(?i)(?:^|[_ .-])label(?:[_ .-]|$)',Path(f).stem)]
   if not explicit:
    import scan_label
    explicit=[f for f in files_ if scan_label.complete_label_scan(f)]
   if len(explicit)>1 and label not in existing:
    # A new side scan can also show the whole label (scanned without turning, TA clear A: 0009 and the separate label
    # scan 0013). Then take the scan with the sharpest label, measured like the label in the side (sharpest_label).
    try:
     import scan_facts_route as FR
     pick=FR.sharpest_label(explicit,release_dpi)
     if pick:explicit=[pick[0]];emit('log',message=f'{label}: {len(pick[4])} scans show the whole label; the sharpest is used ({Path(pick[0]).name})')
    except Exception as e:emit('log',message=f'{label}: choosing the sharpest label failed: {e}')
   if label in existing or len(explicit)!=1:continue
   emit('status',message=f'Exporting the separate label for side {part[-1].upper()}')
   result=timed_facts_part(req,label,explicit,output,work/f'{label}-{uuid.uuid4().hex[:8]}',None,fmt,release_dpi,spindle_scans=files_)
   result['assignmentEvidence']=f'Exported from a separate label scan in the side {part[-1].upper()} slot.'
   results.append(result)
   existing.add(label)
   if result.get('path'):emit('outputs',files=[facts_file(result)])
   for note in result.get('why',[]):emit('warning',message=f'{label}: {note}')
  # No scan shows the whole label (STTOF 2025: the label scans are 102 mm, the label 100 mm), but the side was made
  # and the label is on it: take the separate label from the stitched image of that side (same label route: edge and
  # hole measured, upright on the text). If that fails, no separate label (as before).
  for part,files_ in jobs:
   if part not in ('sidea','sideb','sidec','sided') or part in picture_sides:continue
   label='label'+part[-1]
   side_r=next((r for r in results if r.get('part')==part and r.get('path')),None)
   if any(r.get('part')==label and r.get('path') for r in results) or not side_r:continue
   emit('status',message=f'Exporting the separate label for side {part[-1].upper()} from the merged side (no scan shows the whole label)')
   result=timed_facts_part(req,label,[side_r['path']],output,work/f'{label}-{uuid.uuid4().hex[:8]}',None,fmt,release_dpi,**label_options(side_r))
   if not result.get('path'):
    emit('log',message=f'{label}: no separate label from the merged side ({"; ".join(result.get("why") or [])})');continue
   result['applied']=(result.get('applied','')+' cut from the merged side (no scan shows the whole label)').strip()
   result['assignmentEvidence']=f'Exported from the merged side {part[-1].upper()}; no separate scan showed the whole label.'
   results=[r for r in results if r.get('part')!=label]          # replace a failed separate label (without a file)
   results.append(result);existing.add(label)
   emit('outputs',files=[facts_file(result)])
   for note in result.get('why',[]):emit('warning',message=f'{label}: {note}')
 if fmt=='vinyl':
  by_slot={r['part']:r for r in results}
  for side in ('sidea','sideb','sidec','sided'):
   record,label=by_slot.get(side),by_slot.get('label'+side[-1])
   if not record or not label:continue
   try:
    if orient_record_from_label(record,label):
     emit('status',message=f'{side}: upright from its separate label')
     emit('outputs',files=[facts_file(record)])
    elif orient_record_from_label(record,label,reverse=True):
     emit('status',message=f'{label["part"]}: upright from its verified record centre')
     emit('outputs',files=[facts_file(label)])
   except (OSError,ValueError,cv2.error) as error:
    emit('log',message=f'{side}: separate label orientation unavailable: {error}')
 # Fact: front and back are the same sleeve, so the same size; the inserts of one release are the same print, so the
 # same size. If one deviates, then doubt (with the sizes).
 def dims(r):return sorted(r.get('size_mm') or [0,0])
 changed=[]
 def doubt(r,msg):
  r['verdict']='DOUBT';r.setdefault('why',[]).append(msg)
  if 'keep' not in (r.get('choices') or []):r['choices']=['keep']+list(r.get('choices') or [])
  changed.append(r)
 by_part={}
 for r in results:
  if r.get('path') and not r.get('panels'):by_part.setdefault(r.get('part'),[]).append(r)
 fr,bk=(by_part.get('front') or [None])[0],(by_part.get('back') or [None])[0]
 is_cd=str(fmt).startswith('cd') or any(str(p).startswith('cd') for p in by_part)
 if not is_cd:changed+=same_record_size(by_part)
 if fr and bk and fr.get('size_mm') and bk.get('size_mm') and not is_cd:   # CD: booklet and back are not the same size
  a,b=dims(fr),dims(bk)
  if max(abs(a[0]-b[0]),abs(a[1]-b[1]))>SAME_PRINT_MM:
   m=f'front {a[1]} x {a[0]} mm and back {b[1]} x {b[0]} mm differ; they are the same sleeve, so one side is cut at a print edge'
   doubt(fr,m);doubt(bk,m)
 # Fact: two sides of the same sheet are the same size; different sheets (a booklet of 29 cm and a loose sheet of 30
 # cm) need not be. Doubt only if two inserts are almost the same size (difference between the measuring noise and
 # SAME_SHEET_MM): then it is the same sheet, cut differently.
 ins=by_part.get('insert') or []
 for i,r in enumerate(ins):
  d=dims(r)
  if any(max(abs(d[0]-o[0]),abs(d[1]-o[1]))<=SAME_PRINT_MM for o in (dims(x) for j,x in enumerate(ins) if j!=i)):continue   # there is an insert of the same size
  near=[x for j,x in enumerate(ins) if j!=i and max(abs(d[0]-dims(x)[0]),abs(d[1]-dims(x)[1]))<=SAME_SHEET_MM]
  if near:
   o=dims(near[0])
   doubt(r,f'this insert is {d[1]} x {d[0]} mm, another is {o[1]} x {o[0]} mm: almost the same, so probably the same sheet cut differently')
 if changed:emit('outputs',files=[facts_file(r) for r in {id(r):r for r in changed}.values()])
 # Fact: side A and B (C and D) are the same record: even out the colour difference of the scanner
 made={r['part']:r['path'] for r in results if r.get('path') and r.get('part','').startswith('side')}
 for x,y in (('sidea','sideb'),('sidec','sided')):
  if x in made and y in made:
   emit('status',message=f'Same record, same colour: matching {x} and {y}')
   try:
    cp=subprocess.run([sys.executable,str(TOOLS/'scan_side_colours.py'),made[x],made[y]],capture_output=True,text=True,timeout=600)
    for line in (cp.stdout+cp.stderr).splitlines()[-3:]:emit('log',message=line)
   except subprocess.TimeoutExpired:
    emit('warning',message=f'{x} and {y}: matching the colour took too long and was skipped; both sides are kept as scanned.')
 if fmt=='vinyl':
  openings={}
  for result in results:
   if STOPPED.is_set():return
   review_saved_vinyl(result)
   if result['part'] not in ('sidea','sideb','sidec','sided','labela','labelb','labelc','labeld'):continue
   warning=verify_vinyl_spindle(result,measurements=openings)
   if warning:
    incomplete_check(result,warning)
    emit('warning',message=f'{result["part"]}: {warning}')
  for result,warning in check_record_and_label_openings(results,measurements=openings):
   emit('warning',message=f'{result["part"]}: {warning}')
 add_foldout_panels(req,layout,results)
 files=[]
 for r in results:
  if r.get('panels'):files+=paper_files(r)
  elif r.get('path'):files.append(facts_file(r))
 # Earlier events precede the final repairs and record/label comparisons.
 # A warning alone doesn't update the verdict on an existing preview.
 send_final_changes(files)
 fast=[r.get('part') for r in results if r.get('ocr_fast_only')]
 if fast:
  parts=', '.join(p for p in fast if p)
  if run_format.startswith('cd'):
   emit('warning',message=f'Sleeve used fast text recognition for {parts}. Review their orientation in Final Check.')
  else:
   emit('warning',message=f"Text was read in fast mode only for {parts}: the accurate macOS text recognition was unavailable. Check which way up the labels and stickers are, and the sides. Free up disk space if the disk is nearly full, or restart the Mac; that usually brings it back.")
 (output/'Studio-processing.json').write_text(json.dumps({'action':'scan','route':'facts','format':run_format,'release_dpi':release_dpi,'inputs':rows,'outputs':files,'results':results,'discogs':req.get('discogs','')},ensure_ascii=False,indent=2))
 if not files:raise ValueError('No processed images were made: '+' '.join(f"{r.get('part')}: {'; '.join(r.get('why') or ['no reason'])}." for r in results))
 # A part that could not be made has no file and so is not in the final check: report it here clearly, with the reason
 # (never let it vanish silently).
 failed=[r for r in results if not r.get('path') and not r.get('panels')]
 good=sum(r.get('verdict')=='GOOD' and bool(r.get('path') or r.get('panels'))
          and all(p.get('verdict','GOOD')=='GOOD' for p in r.get('panels') or []) for r in results)
 doubt=len(results)-good-len(failed)
 note=(' Missing according to Discogs: side '+', '.join(x.upper() for x in missing)+'.') if missing else ''
 fail_note=''.join(f" NOT MADE: {r.get('part')} – {'; '.join(r.get('why') or ['no reason given'])}." for r in failed)
 for r in failed:emit('warning',message=f"NOT MADE: {r.get('part')} – {'; '.join(r.get('why') or ['no reason given'])}")
 emit('complete',message=f'{len(results)} parts processed: {good} good'+(f', {doubt} in doubt' if doubt else '')+(f', {len(failed)} not made' if failed else '')+('. Decide in the Final Check.' if doubt else '.')+fail_note+note,path=str(output))

OTHER_SIDE={'sidea':'sideb','sideb':'sidea','sidec':'sided','sided':'sidec'}
def other_side_file(part,path):
 """The file of the other side of the same record, next to this one, or None."""
 me=Path(path);mate=me.with_name(re.sub(r'_'+part+r'(?=(_\d+)?$)','_'+OTHER_SIDE[part],me.stem)+me.suffix)
 return mate if mate!=me and mate.exists() else None

def match_other_side(part,path,mate):
 """This side gets the colour of its other side, which is already evened out and stays so."""
 other=OTHER_SIDE[part]
 try:
  cp=subprocess.run([sys.executable,str(TOOLS/'scan_side_colours.py'),str(path),str(mate),'--first-only'],capture_output=True,text=True,timeout=600)
  for line in (cp.stdout+cp.stderr).splitlines()[-3:]:emit('log',message=line)
 except subprocess.TimeoutExpired:emit('warning',message=f'{part}: matching the colour to {other} took too long; kept as scanned.')

def earlier_other_side(part,earlier):
 """The other side in the run of the earlier version. Only in a folder of a scan run: elsewhere it can be a colour copy."""
 for path in earlier:
  if not run_facts(Path(path).parent):continue
  mate=other_side_file(part,path)
  if mate:return mate
  kept=scan_legacy.load(Path(path).parent/'Studio-processing.json').get('other_side') or ''   # made again before
  if kept and Path(kept).exists():return Path(kept)
 return None

def rotate_colour_choice(req, previous, part, scans, angle):
 """Turn the exact color copy shown in Final Check and keep its previous version."""
 from PIL import Image, PngImagePlugin
 turns={90:Image.Transpose.ROTATE_270,180:Image.Transpose.ROTATE_180,270:Image.Transpose.ROTATE_90}
 if angle not in (0,*turns) or previous.suffix.lower()!='.png':
  raise ValueError('Choose a quarter turn for the color copy.')
 destination=next_colour_path(previous,previous.parent)
 temporary=destination.with_name(f'.turn-{uuid.uuid4().hex}.png')
 try:
  Image.MAX_IMAGE_PIXELS=None
  with Image.open(previous) as image:
   metadata=PngImagePlugin.PngInfo()
   for key,value in image.text.items():metadata.add_itxt(key,value)
   options={key:image.info[key] for key in ('icc_profile','dpi','transparency') if key in image.info}
   if angle in (90,270) and 'dpi' in options:options['dpi']=tuple(reversed(options['dpi']))
   rotated=image.transpose(turns[angle]) if angle else image
   rotated.save(temporary,pnginfo=metadata,**options)
  os.replace(temporary,destination)
 finally:
  temporary.unlink(missing_ok=True)
 why=[reason for reason in req.get('why',[]) if not reason.startswith('which way is up:')]
 choice=f'Turned {angle}° clockwise' if angle else 'Kept the shown orientation'
 applied=f'{choice} (your decision); color kept'
 choices=[c for c in req.get('choices',[]) if c!='keep' and not c.startswith('rotate')]
 result={'path':str(destination),'part':part,'scans':scans,'verdict':'DOUBT' if why else 'GOOD',
         'why':why,'choices':['keep',*choices] if why else [],'applied':applied,'seamDetails':req.get('seamDetails'),
         'upright':{'verdict':'GOOD','read_upright':[f'{choice} from the color copy (your decision).']}}
 file=dict(facts_file(result),replace=True,previousVersion=str(previous))
 emit('outputs',files=[file])
 audit_files(req,[file],'colour')
 emit('complete',message=f'{part}: {verdict_word(result)} ({applied})')


def facts_decide(req,work):
 """Decision of the user for one part: remember it and make that part again."""
 part=req.get('part');files=req.get('scans') or []
 if part not in PARTS or not files:raise ValueError('Choose a part to decide on.')
 choice=req.get('choice','');decision={}
 if choice in ('keep','square'):decision['crop']=choice
 elif choice.startswith('rotate'):decision['rotate']=int(choice[6:] or 0)
 else:raise ValueError('Unknown choice.')
 old=Path(req.get('path','')) if req.get('path') else None
 if req.get('colourCopy') and 'rotate' in decision:
  if old is None or not old.is_file():raise ValueError('The color copy is no longer available.')
  rotate_colour_choice(req,old,part,files,decision['rotate']);return
 if choice=='keep' and old and old.exists():
  # "Leave as is" = done: the existing file stays exactly as it is, make nothing again.
  sys.path.insert(0,str(TOOLS));import scan_facts_route as FR
  FR.save_decision(os.path.dirname(files[0]),files,part,decision)
  result={'path':str(old),'part':part,'scans':files,'verdict':'GOOD','why':[],'choices':[],'applied':'kept as it is (your decision)'}
  emit('outputs',files=[dict(facts_file(result),replace=True)])
  emit('complete',message=f'{part}: kept as it is. Nothing changed.');return
 output=old.parent if old else Path(req['output'])
 # Fact: a decision only changes what you choose. The part is made again with the same format, packaging and
 # resolution as the first time.
 fmt,release_dpi=run_facts(output) or (release_format(req,[part]),0.0)
 if fmt=='vinyl' and part in ('front','back') and old:
  packaging=(side_result_for(output,old) or {}).get('packaging')
  if packaging:req=dict(req,packaging=packaging)
 if fmt.startswith('cd'):req=dict(req,format='cd')         # one part on its own does not show that the release is a CD
 if part=='back' and fmt in ('cd-digipak','cd-digisleeve'):
  front=previous_digipak_front([output])
  if front:req=dict(req,digipakFront=front)
 parent_side=label_parent(part,files) if fmt=='vinyl' else None
 result=facts_part(req,part,files,output,work/f'decide-{uuid.uuid4().hex[:8]}',decision,fmt,release_dpi,target=old if old and old.suffix.lower()=='.png' else None,**label_options(parent_side))
 if old and result.get('path') and Path(result['path'])!=old and old.exists():
  shutil.move(result['path'],old);result['path']=str(old)
 # Fact: side A and B (C and D) are the same record. A side that is made again gets the colour of its other side again
 # (which is already evened out and stays so); without this they drifted apart after a decision.
 if result.get('path') and part in OTHER_SIDE:
  mate=other_side_file(part,result['path'])
  if mate:match_other_side(part,result['path'],mate)
 verify_source_result(result,fmt)
 if fmt=='vinyl':review_saved_vinyl(result)
 if fmt=='vinyl' and part.startswith(('side','label')):
  verify_reprocessed_opening(result,parent_side)
 if result.get('path'):emit('outputs',files=[dict(item,replace=True) for item in paper_files(result)])
 emit('complete',message=f'{part}: {verdict_word(result)}'+(f' ({result.get("applied")})' if result.get('applied') else ''))


def booklet_occurrence(earlier):
 for filename in earlier:
  path=Path(filename)
  previous=side_result_for(path.parent,path)
  if previous and previous.get('part')=='insert':
   n=previous.get('occurrence')
   if isinstance(n,int) and n>0:return n
   match=re.search(r'_insert_([1-9][0-9]*)$',path.stem)
   if match:return int(match[1])
 return 1


def scan(req,rows,work):
 """Facts route only: you put the scans in slots (one slot = one part), Sleeve cuts out and sets upright by facts. No
 old rules, no guessed arrangement."""
 selected=[row for row in rows if not row.get('reference')]
 if not selected:raise ValueError('Only reference images are selected. Add the original scans too.')
 if req.get('rerunPart'):
  part=req['rerunPart']
  if part not in PARTS:raise ValueError('Choose a valid part.')
  if any(row.get('reference') for row in rows):raise ValueError('Choose only the source images for this part.')
  output=job_folder(req,'Scans');emit('destination',path=str(output))
  # the same resolution as in the full run: a scan without one takes it from the other scans of the release
  req,previous_dpi=earlier_facts(req)
  release_dpi=previous_dpi or release_resolution(req.get('releaseScans') or [row['path'] for row in rows])[0]
  fmt=release_format(req,[part])
  if part=='back' and fmt in ('cd-digipak','cd-digisleeve'):
   front=previous_digipak_front(Path(path).parent for path in req.get('earlier') or [])
   if front:req=dict(req,digipakFront=front)
  sources=[row['path'] for row in rows]
  parent_side=label_parent(part,sources) if fmt=='vinyl' else None
  options=label_options(parent_side)
  if fmt=='vinyl' and part=='insert':
   # A colour or renamed copy may no longer be next to the original run report.
   page=rows[0].get('occurrence')
   options['occurrence']=page if isinstance(page,int) and page>0 else booklet_occurrence(req.get('earlier') or [])
  result=facts_part(req,part,sources,output,work/f'rerun-{uuid.uuid4().hex[:8]}',None,fmt,release_dpi,**options)
  if not result.get('path'):raise ValueError('This part could not be made: '+'; '.join(result.get('why',[])))
  # Fact: side A and B (C and D) are the same record, so the same size and colour, as in the full run. The other side
  # itself stays as it is.
  mate=earlier_other_side(part,req.get('earlier') or []) if part in OTHER_SIDE else None
  if mate:
   there=side_result_for(mate.parent,mate)
   if there and there.get('size_mm') and result.get('size_mm'):
    size,prior=result['size_mm'][0],there['size_mm'][0]
    if size>prior:same_record_size({part:[result],OTHER_SIDE[part]:[there]})
    elif prior-size>.3+1e-8:size_warning(result,size,prior)
   match_other_side(part,result['path'],mate)
  verify_source_result(result,fmt)
  if fmt=='vinyl':review_saved_vinyl(result)
  if fmt=='vinyl' and part in (*OTHER_SIDE,'labela','labelb','labelc','labeld'):
   verify_reprocessed_opening(result,parent_side)
  files=paper_files(result)
  emit('outputs',files=files)
  (output/'Studio-processing.json').write_text(json.dumps({'action':'scan','route':'facts','format':fmt,'release_dpi':release_dpi,'inputs':rows,'outputs':files,'results':[result],'other_side':str(mate or ''),'discogs':req.get('discogs','')},ensure_ascii=False,indent=2))
  emit('complete',message=f'{part}: {verdict_word(result)}',path=str(output));return
 layout=layout_from_groups(rows)
 if any(group['part'] not in PARTS for group in layout):
  raise ValueError('Give every slot its part (Front, Back, Side A …) before processing.')
 # Keep a confirmed detail scan in the saved layout, even when processed with the main front.
 saved_layout=layout
 # Two 'front' slots, one of which is a single scan with a complete rectangular window: that is the detail scan of the
 # window (US white EYES), not a second front. It goes to the front as windowDetail.
 fronts=[g for g in layout if g['part']=='front']
 if len(fronts)==2 and not req.get('windowDetail'):
  import scan_window_detail as WD
  single=[g for g in fronts if len(g['files'])==1 and WD.has_window(g['files'][0])]
  if len(single)==1 and not is_cd(req):
   # Bind this exception to the confirmed window and its exact front stack.
   # A single file in one of two front slots is not proof of a window.
   single[0]['window_detail_stamps']={Path(path).name:reference_stamp(Path(path)) for front in fronts for path in front['files']}
   req['windowDetail']=single[0]['files'][0];layout=[g for g in layout if g is not single[0]]
   emit('log',message=f"front: {single[0]['files'][0]} is a detail scan of the window; used for the window")
 # A release can carry several distinct stickers. Each CD sticker has its
 # own single scan and gets the same occurrence numbering as inserts.
 repeatable={'insert','unknown'}
 stickers=[g['files'] for g in layout if g['part']=='sticker']
 if len(stickers)>1 and all(len(files)==1 for files in stickers) and len({files[0] for files in stickers})==len(stickers) and is_cd(req):
  repeatable.add('sticker')
 seen={}
 for g in layout:
  if g['part'] and g['part'] not in repeatable and g['part'] in seen:
   hint=' Inside is one opened gatefold sleeve; for loose sheets or booklet pages use Insert slots (as many as you need).' if g['part']=='inside' else ''
   raise ValueError(f"Two slots are both '{g['part']}' ({', '.join(Path(f).name for f in seen[g['part']])} and {', '.join(Path(f).name for f in g['files'])}). Check the slots in Arrange Scans."+hint)
  seen.setdefault(g['part'],g['files'])
 # Fact: if a scan is named after a part (…_cd.png) and lies in a slot of another part, report it
 for g in layout:
  for f in g['files']:
   last=re.split(r'[_\- ]',Path(f).stem.lower())[-1]
   if last in PARTS and g['part'] and last!=g['part'] and not (last.startswith('insert') and g['part'].startswith('insert')):
    emit('warning',message=f"{Path(f).name} is named '{last}' but lies in the slot '{g['part']}'. Check the slots.")
 if not layout:
  # Fact: if every file is named after its part (front, back, cd, inlay …), every scan is its own slot (for example a
  # CD: each part fits in one scan).
  named=[r for r in rows if not r.get('reference')]
  # last word of the name: 'front', '2015_hold_me_front', 'Deena cd' …
  stems=[re.split(r'[_\- ]',Path(r['path']).stem.lower())[-1] for r in named]
  if named and all(stem in PARTS for stem in stems) and len(set(stems))==len(stems):
   layout=[{'part':stem,'files':[r['path']]} for stem,r in zip(stems,named)]
   for r,stem in zip(named,stems):r['group']=stem;r['part']=stem
   req=dict(req,slotReasons={stem:f'The source filename ends in {stem}.' for stem in stems})
   emit('status',message='Each file is named after its part; using one slot per file.')
 if not layout:
  raise ValueError('Put the scans in slots first (Arrange Scans…). Sleeve works only from your slots and the facts; it doesn’t guess which scans belong together.')
 loose=[Path(r['path']).name for r in rows if not r.get('reference') and not str(r.get('group') or '').strip()]
 if loose:
  raise ValueError('Unassigned scans: '+', '.join(loose)+'. Assign each scan in Arrange Scans or mark it as reference only.')
 remember_layout(rows,saved_layout or layout)
 facts_scan(req,rows,layout,work)


def colour_destination(source):
 # Follow only explicit legacy colour provenance, never a raw scan source.
 current=Path(source);seen=set()
 for _ in range(16):
  if str(current) in seen:break
  seen.add(str(current))
  try:
   data=scan_legacy.load(current.parent/'Studio-processing.json')
   if data.get('action')!='colour':break
   previous=next((item.get('source') for item in data.get('outputs',[]) if Path(item.get('path',''))==current),None)
   if not previous or not Path(previous).is_file():break
   current=Path(previous)
  except (OSError,ValueError,TypeError):break
 return current.parent

def readable_reference(ref,work):
 """Sleeve 0.5.59: the colour step cannot open an iPhone photo (HEIC/HEIF) (Hotel New York 2022 magenta: 'cannot
 identify image file IMG_4532.HEIC'). Then sips makes a JPEG in the working folder: same image, same colour
 profile. Other photos stay as they are."""
 if ref.suffix.lower() not in ('.heic','.heif'):return ref
 out=Path(work)/(ref.stem+'_reference.jpg')
 r=subprocess.run(['/usr/bin/sips','-s','format','jpeg','-s','formatOptions','100',str(ref),'--out',str(out)],capture_output=True,text=True)
 if r.returncode or not out.is_file():raise ValueError(f'The reference photo {ref.name} could not be read (HEIC to JPEG failed).')
 return out

def colour(req,rows,work):
 if req.get('reflectionTreatment','off')!='off':
  reduce_vinyl_reflections(req,rows)
  return
 import scan_colour as C
 ref=Path(req.get('reference','')).expanduser()
 if not ref.is_file():raise ValueError('First choose your own photo or a Discogs reference photo.')
 ref=readable_reference(ref,work)
 strength=float(req.get('strength',1))
 if not 0<=strength<=1:raise ValueError('The color strength must be between 0 and 100%.')
 lightness=float(req.get('lightness',0));vividness=float(req.get('vividness',1))
 if not -10<=lightness<=10:raise ValueError('Brightness must be between -10 and +10.')
 if not .8<=vividness<=1.3:raise ValueError('Vividness must be between 80 and 130%.')
 scope=req.get('scope','vinyl')
 if scope not in ('vinyl','photo'):raise ValueError('Choose vinyl records or a cover.')
 rows=[row for row in rows if not row.get('reference')]
 if not rows:raise ValueError('First check the images you want to adjust.')
 if scope=='photo' and len(rows)!=1:raise ValueError('Choose one cover for the matching reference photo.')
 if scope=='vinyl':
  from PIL import Image
  import scan_cutout as CU
  for row in rows:
   part=row.get('part','unknown')
   if part!='unknown' and not part.startswith('side'):raise ValueError('For vinyl color, only vinyl sides may be checked. A cover isn’t adjusted with a record photo.')
   with Image.open(row['path']) as im:
    if im.mode!='RGBA':raise ValueError('Use cut-out vinyl records with transparency here. Process the scans first.')
    probe=im.getchannel('A');probe.thumbnail((1400,1400))
    if CU.already_cut(probe) is None:raise ValueError('A selected image isn’t a cut-out record yet. Process the scans first.')
 output=colour_destination(rows[0]['path']);emit('destination',path=str(output))
 target=C.shared_target([row['path'] for row in rows],str(ref)) if scope=='vinyl' else None
 files=[colour_copy(row,ref,strength,scope,i,len(rows),lightness,vividness,target) for i,row in enumerate(rows)]
 if not files:raise ValueError('No color suggestions were made. Choose a source image too.')
 colour_metadata(ref,strength,scope,rows,files,lightness=lightness,vividness=vividness)
 emit('complete',message=f"{len(files)} new color cop{'ies' if len(files)!=1 else 'y'} saved. See New Colors; the originals are kept.",path=str(output))

def reduce_vinyl_reflections(req,rows):
 import tempfile
 from PIL import Image
 from scan_cutout import already_cut
 from scan_vinyl_glare import correct_shared_exports

 mode=req.get('reflectionTreatment')
 if req.get('scope')!='vinyl' or mode not in ('black','clear','colored'):
  raise ValueError('Choose a vinyl type to reduce reflections.')
 wanted={Path(path).resolve() for path in req.get('reflectionTargets',[])}
 refine={Path(path).resolve() for path in req.get('reflectionRefineTargets',[])} & wanted
 rows=[row for row in rows if not row.get('reference') and not row.get('partial')]
 sides=('sidea','sideb','sidec','sided')
 available={Path(row['path']):row['part'] for row in rows if row['part'] in sides}
 if not wanted or not wanted.issubset(available):
  raise ValueError('First check the cut-out vinyl sides you want to adjust.')

 pairs=[]
 for folder in dict.fromkeys(path.parent for path in available if path in wanted):
  for parts in (sides[:2],sides[2:]):
   candidates=[[path for path,part in available.items() if part==side and path.parent==folder] for side in parts]
   if not any(path in wanted for group in candidates for path in group):continue
   if any(len(group)!=1 for group in candidates):
    raise ValueError('Add both matching sides of one record from the same folder.')
   pair=[group[0] for group in candidates]
   names=[re.match(r'(.+)_side[abcd](?:'+scan_legacy.COLOUR_COPY+r')?(?:_\d+)?$',path.stem,re.I) for path in pair]
   if all(names) and names[0][1].casefold()!=names[1][1].casefold():
    raise ValueError('These filenames indicate two different records. Choose matching sides.')
   pairs.append((folder,pair))

 files=[]
 for folder,pair in pairs:
  if STOPPED.is_set():break
  dpis=[];label_radii=[]
  for path in pair:
   if path.suffix.lower()!='.png':raise ValueError('Use the cut-out PNGs from Process Scans.')
   with Image.open(path) as image:
    if image.mode!='RGBA':raise ValueError('Use the cut-out PNGs from Process Scans.')
    dpi=image.info.get('dpi',())
    if len(dpi)!=2 or not (72<dpi[0]<=4800 and abs(dpi[0]-dpi[1])<.1):
     raise ValueError('The PNG must have a valid scan resolution.')
    alpha=image.getchannel('A');alpha.thumbnail((1400,1400))
    if already_cut(alpha) is None:raise ValueError('The vinyl sides need a round, transparent cutout.')
    dpis.append(round(dpi[0]) if abs(dpi[0]-round(dpi[0]))<.05 else dpi[0])
   label=path.with_name(path.stem+'_label.png')
   if label.is_file():
    with Image.open(label) as image:
     label_dpi=image.info.get('dpi',())
     if len(label_dpi)==2 and label_dpi[0]>72 and max(image.size)/min(image.size)<1.02:
      label_radii.append(max(image.size)*25.4/(2*label_dpi[0]))
  selected=[index for index,path in enumerate(pair) if path in wanted]
  refined=[index for index,path in enumerate(pair) if path in refine]
  emit('status',message='Comparing reflections on both sides…')
  emit('progress',fraction=None,phase='Measuring reflections')
  with tempfile.TemporaryDirectory(prefix='.sleeve-reflections-',dir=folder) as spool:
   staged=[Path(spool)/path.name for path in pair]
   for source,copy in zip(pair,staged):shutil.copyfile(source,copy)
   evidence=correct_shared_exports(staged,dpis,label_radii=label_radii,
                                  dark_mode='reconstruct' if mode=='black' else None,
                                  refine=selected if mode=='clear' else refined,
                                  refine_inner=refined if mode=='clear' else (),
                                  colored=mode=='colored')
   if not evidence:
    emit('warning',message=f'{pair[0].name} and {pair[1].name}: no matching reflection could be confirmed.')
    continue
   if STOPPED.is_set():break
   for index in selected:
    source=pair[index];destination=next_colour_path(source,folder)
    staged[index].replace(destination)
    item={'path':str(destination),'source':str(source),'part':available[source],'partial':False,
          'applied':'Reduced reflections','vinyl_glare':evidence[index]}
    files.append(item)
    emit('outputs',files=[item])
 if files:
  for folder in {Path(item['source']).parent for item in files}:
   output=[item for item in files if Path(item['source']).parent==folder]
   metadata=folder/'.sleeve'/'colour'/uuid.uuid4().hex
   metadata.mkdir(parents=True)
   (metadata/'Studio-processing.json').write_text(json.dumps({'action':'colour','reflectionTreatment':mode,'outputs':output},indent=2))
 else:
  emit('complete',message='No reflection correction was confirmed.');return
 emit('complete',message=f'{len(files)} reflection-adjusted copies saved.',path=str(Path(files[0]['path']).parent))

def same_pixels(a,b):
 from PIL import Image,ImageChops
 with Image.open(a) as x,Image.open(b) as y:
  return x.size==y.size and ImageChops.difference(x.convert('RGB'),y.convert('RGB')).getbbox() is None

def next_colour_path(source,folder):
 stem=re.sub(r'(?:'+scan_legacy.COLOUR_COPY+r'(?:_\d+)?)+$','',source.stem)+'_color'
 destination=folder/(stem+'.png');suffix=2
 while destination.exists():
  destination=folder/(stem+'_'+str(suffix)+'.png');suffix+=1
 return destination

def colour_copy(row,ref,strength,scope,i,total,lightness=0.,vividness=1.,target=None):
 import scan_colour as C
 src=Path(row['path']);output=colour_destination(src);dst=next_colour_path(src,output)
 emit('status',message=f'New color for {i+1} of {total}: {src.name}')
 temporary=output/('.proposal-'+uuid.uuid4().hex+'.png')
 if scope=='vinyl':
  with contextlib.redirect_stdout(io.StringIO()) as captured:C.recolor(str(src),str(ref),str(temporary),strength,lightness=lightness,vividness=vividness,shared=target,progress=lambda fraction,phase:emit('progress',fraction=fraction,index=i+1,total=total,phase=phase))
  emit('log',message=captured.getvalue())
 else:
  run([TOOLS/'scan_discogs.py',src,ref,'--colour-only','--out',temporary])
  if temporary.is_file() and same_pixels(src,temporary):
   temporary.unlink()
   raise ValueError('The color of this cover was not changed: there is too little color on it to compare with the photo. No copy was made; the original is kept.')
 os.replace(temporary,dst)
 file={'path':str(dst),'source':str(src),'part':row.get('part','unknown'),'partial':False}
 emit('outputs',files=[file])
 return file

def colour_metadata(ref,strength,scope,rows,files,**extra):
 output=colour_destination(rows[0]['path'])
 metadata_folder=output/'.sleeve'/'colour'/uuid.uuid4().hex
 reference_folder=metadata_folder/'Reference';reference_folder.mkdir(parents=True)
 shutil.copy2(ref,reference_folder/('Used-photo'+ref.suffix.lower()))
 (metadata_folder/'Studio-processing.json').write_text(json.dumps({'action':'colour','source_reference':str(ref),'strength':strength,'scope':scope,'inputs':rows,'outputs':files,**extra},ensure_ascii=False,indent=2))

def discogs_release(url):
 import scan_name as N
 match=re.search(r'/(release|master)/(\d+)',urllib.parse.urlparse(url).path)
 release=N.get('https://api.discogs.com/'+('masters' if match[1]=='master' else 'releases')+'/'+match[2])
 if match[1]=='master':release=N.get('https://api.discogs.com/releases/'+str(release['main_release']))
 return release

def names_preview(req,rows):
 import scan_name as N
 emit('status',message='Fetching file names from Discogs…')
 url=release_url(req.get('discogs',''));N.get=functools.lru_cache(maxsize=32)(N.get)
 proposals=[];used=set()
 for row in rows:
  if row.get('reference'):continue
  p=Path(row['path']);part=row['part']
  if part not in PARTS:raise ValueError('First choose the part for each image before asking for file names.')
  # a separate label is called '…_sidea_label' during processing; renaming gives the same name
  side_part=re.fullmatch(r'label([abcd])',part)
  name=(N.release_name(url,'side'+side_part[1],req.get('variant',''),req.get('year',''))+'_label' if side_part else N.release_name(url,part,req.get('variant',''),req.get('year','')))+p.suffix.lower()
  base=Path(name)
  occurrence=row.get('occurrence') if part=='insert' else None
  if isinstance(occurrence,int) and occurrence>1:name=base.stem+'_'+str(occurrence)+base.suffix
  i=2
  while name.casefold() in used:name=base.stem+'_'+str(i)+base.suffix;i+=1
  used.add(name.casefold());st=p.stat();proposals.append({'source':str(p),'newName':name,'part':part,'size':st.st_size,'mtime':st.st_mtime_ns})
 emit('names',rows=proposals);emit('complete',message='Names fetched. Check the suggestion before saving.')

def independent_copy(source,destination):
 # APFS copy-on-write, with an independent inode. Never use hard links.
 try:
  libc=ctypes.CDLL('/usr/lib/libSystem.B.dylib',use_errno=True)
  if libc.clonefile(os.fsencode(source),os.fsencode(destination),0)==0:return
 except (AttributeError,OSError):pass
 shutil.copy2(source,destination)

def names_apply(req,rows):
 proposals=req.get('proposals',[])
 if not proposals:raise ValueError('Fetch the suggested names first.')
 allowed={row['path'] for row in rows};checked=[];used=set()
 for row in proposals:
  src=Path(row['source']).resolve();name=row['newName']
  if str(src) not in allowed or not name or Path(name).name!=name or name in ('.','..') or name.casefold() in used:raise ValueError('The name suggestion is invalid. Fetch it again.')
  if Path(name).suffix.lower() not in EXTS:raise ValueError('The file extension in the suggestion is invalid.')
  st=src.stat()
  if st.st_size!=row['size'] or st.st_mtime_ns!=row['mtime']:raise ValueError('A source file has changed. Fetch the names again.')
  used.add(name.casefold());checked.append((src,name))
 output=job_folder(req,'New Names');emit('destination',path=str(output));mapping={}
 for src,name in checked:
  dst=output/name;temporary=output/('.copy-'+uuid.uuid4().hex+dst.suffix);independent_copy(src,temporary);os.replace(temporary,dst);mapping[str(dst)]=str(src)
 occurrences={row['path']:row['occurrence'] for row in rows if row.get('part')=='insert'
              and isinstance(row.get('occurrence'),int) and row['occurrence']>0}
 files=report_outputs(output,mapping,parts={row['newName']:row['part'] for row in proposals if row.get('part') in PARTS},
                      occurrences=occurrences)
 (output/'Name-changes.json').write_text(json.dumps(proposals,ensure_ascii=False,indent=2))
 emit('complete',message=f'{len(files)} copies saved with new names.',path=str(output))

def component_quality(path):
 """Messages from stitching (seam through shifted text, label orientation not checked with Discogs) that belong to
 this result. A _color copy gets the messages of the original."""
 path=Path(path);base=re.sub(scan_legacy.COLOUR_COPY+r'(?:_\d+)?$','',path.stem)+path.suffix
 for folder in (path.parent,colour_destination(path)):
  try:records=json.loads((folder/scan_legacy.PARTS_FILE).read_text()).get('files',[])
  except (OSError,ValueError,TypeError):continue
  for record in records:
   if isinstance(record,dict) and record.get('name') in (path.name,base):
    return [str(note) for note in record.get('quality',[]) if note]
 return []

def disc_outline(image):
 image.thumbnail((1400,1400));mask=numpy.asarray(image.getchannel('A'))>128
 contours,_=cv2.findContours(mask.astype(numpy.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
 if not contours:raise ValueError('No visible disc in the transparency mask.')
 contour=max(contours,key=cv2.contourArea)
 if len(contour)<5:raise ValueError('The round edge couldn’t be measured.')
 (cx,cy),(a,b),angle=cv2.fitEllipse(contour)
 return mask,(cx,cy),(a,b)


def verify_cd_opening(result):
 from PIL import Image
 try:
  with Image.open(result['path']) as image:
   audit=disc_geometry(image,result['part'],result.get('cd_spindle_check'))
 except (OSError,ValueError,cv2.error):
  incomplete_check(result,'The CD centre could not be measured in the saved file.')
  return
 if audit['message']:incomplete_check(result,audit['message'])


def cd_centre_issue(mask,cx,cy,radius,ppm,source):
 # Inspect the actual opening independently of the circular outer contour.
 x,y=round(cx),round(cy)
 h,w=mask.shape
 missing='No enclosed transparent CD centre detected.'
 if radius<=0 or not (0<=x<w and 0<=y<h) or mask[y,x]:return missing
 transparent=(~mask).astype(numpy.uint8)
 area,_,_,(left,top,width,height)=cv2.floodFill(transparent,None,(x,y),2)
 if min(left,top,w-left-width,h-top-height)<=0:return missing
 r=float(numpy.sqrt(area/numpy.pi))
 ring=bool(source.get('remove_stack_ring'))
 # Without reliable physical scale allow for smaller discs and legacy hub crops.
 if not .10*radius<=r<=(.43 if ring else .27)*radius:
  return 'The transparent CD centre is outside the expected size range.'
 if ppm:
  diameter=2*r/ppm
  if not 12<=diameter<=(48 if ring else 25):
   return 'The transparent CD centre is outside the expected size range.'
  expected=source.get('diameter_mm')
  if expected and not ring and abs(diameter-expected)>max(.20,2.5/ppm):
   return f'The CD centre measures {diameter:.2f} mm, compared with {expected:.2f} mm in the scan.'
 hole=numpy.uint8(transparent[top:top+height,left:left+width]==2)
 contour=max(cv2.findContours(hole,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
 (hx,hy),_=cv2.minEnclosingCircle(contour)
 if numpy.hypot(left+hx-cx,top+hy-cy)>max(2,.04*radius):
  return 'The transparent CD centre is displaced.'
 distances=numpy.linalg.norm(contour[:,0]-[hx,hy],axis=1)
 if numpy.max(abs(distances-r))>max(2,.04*r):
  return 'The transparent CD centre is not round.'
 # Ignore tiny antialias artefacts. A second enclosed hole can fall entirely
 # inside the central area excluded by the missing-interior check.
 contours,hierarchy=cv2.findContours(mask.astype(numpy.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
 if hierarchy is not None and sum(parent>=0 and cv2.contourArea(c)>max(6,(.006*radius)**2)
                                  for c,(_,_,_,parent) in zip(contours,hierarchy[0]))>1:
  return 'The CD has more than one transparent opening.'
 return None


def disc_geometry(image,part,source=None):
 """Use the same measurements for the saved verdict and the app's Final Check."""
 if 'A' not in image.getbands():
  return dict(round=None,missingInteriorPercent=None,
              message=('No enclosed transparent CD centre detected.' if part in CD_DISC_PARTS
                       else 'Roundness can’t be measured automatically without a transparent crop.'))
 width=image.width
 dpi=(image.info.get('dpi') or (0,))[0]
 mask,(cx,cy),(a,b)=disc_outline(image)
 radius=(a+b)/4
 result=dict(round=bool(min(a,b)>0 and max(a,b)/min(a,b)<1.005),message='')
 yy,xx=numpy.ogrid[:mask.shape[0],:mask.shape[1]]
 distance=numpy.hypot(xx-cx,yy-cy)
 inner=.32
 if part in CD_DISC_PARTS:
  ppm=dpi/25.4*mask.shape[1]/width
  if ppm and not 70<=2*radius/ppm<=125:ppm=0
  issue=cd_centre_issue(mask,cx,cy,radius,ppm,source or {})
  result.update(centreOpen=not issue,message=issue or '')
  if (source or {}).get('remove_stack_ring'):inner=.45
 annulus=(distance>inner*radius)&(distance<.97*radius)
 missing=float(100*(annulus&~mask).sum()/max(1,annulus.sum()))
 result['missingInteriorPercent']=round(missing,4)
 if result['missingInteriorPercent']>=.2:
  warning=f'About {missing:.1f}% is missing inside the disc. Check the source image.'
 elif not result['round']:warning='The outer edge wasn’t measured as reliably round.'
 else:warning=''
 result['message']=' '.join(filter(None,[result['message'],warning]))
 return result


def audit_files(req,files,action):
 from PIL import Image
 import numpy as np,cv2
 Image.MAX_IMAGE_PIXELS=None
 audits=[]
 rows={str(Path(row['path']).resolve()):row for row in req.get('inputs',[])}
 for i,file in enumerate(files):
  p=Path(file['path']);row=rows.get(file.get('source',''),rows.get(str(p),{}))
  match=re.search(r'_(side[abcd]|cd\d*|front|back|inside|insert|inlay|sticker)(?:'+scan_legacy.COLOUR_COPY+r')?(?:_\d+)?$',p.stem)
  part=file.get('part') or (match[1] if match else row.get('part','unknown'))
  emit('progress',fraction=None,index=i+1,total=len(files),phase='Final check')
  emit('status',message=f'File check {i+1} of {len(files)}: {p.name}')
  result={'path':str(p),'readable':False,'part':part,'round':None,'missingInteriorPercent':None,
          'namesApplied':action=='namesApply' or (action=='scan' and bool(file.get('namesApplied'))),
          'colourApplied':action=='colour','colourKnown':action in ('scan','colour'),'message':''}
  try:
   before=p.stat()
   result['signature']=f'{before.st_size}:{before.st_mtime_ns//10**9}:{before.st_mtime_ns%10**9}'
   with Image.open(p) as image:
    result.update(width=image.width,height=image.height)
    image.verify()
   # Container checks alone miss truncated TIFF/JPEG pixel data.
   with Image.open(p) as image:
    for frame in range(getattr(image,'n_frames',1)):
     image.seek(frame)
     image.load()
    if part.startswith('side') or part.startswith('cd'):
     if image.tell():image.seek(0)
     result.update(disc_geometry(image,part,file.get('cd_spindle_check')))
   if action=='scan' and req.get('discogs') and req.get('useNames',True) and not result['namesApplied']:
    emit('warning',message=f'{p.name}: Discogs file name not confirmed. Check the saved name.')
   if part in CD_DISC_PARTS:result.setdefault('centreOpen',False)
   after=p.stat()
   if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:raise ValueError('The file changed during the check.')
   result['signature']=f'{after.st_size}:{after.st_mtime_ns//10**9}:{after.st_mtime_ns%10**9}'
   result['readable']=True
   if file.get('partial'):result['message']='Interrupted run; this result must be checked again.'
   notes=component_quality(p)
   if notes:result['message']=' '.join([result['message']]+notes if result['message'] else notes)
  except Exception as error:result['message']=str(error)
  audits.append(result);emit('audit',audits=[result])
 if any(not row['readable'] for row in audits):raise ValueError('A result couldn’t be read completely. The queue is paused; see the final check.')
 return audits

def fingerprint(path):
 st=Path(path).stat()
 return f'{st.st_size}:{st.st_mtime_ns//10**9}:{st.st_mtime_ns%10**9}'

def manual_crop(req,rows,work):
 import math,numpy as np
 from PIL import Image,ImageOps,PngImagePlugin
 if len(rows)!=1:raise ValueError('Choose exactly one source image for the round crop.')
 row=rows[0];src=Path(row['path']);expected=req.get('sourceSignature')
 if not expected or fingerprint(src)!=expected:raise ValueError('The source image has changed. Open the crop again.')
 cx,cy,diameter=[float(req[key]) for key in ('cropX','cropY','cropDiameter')]
 if not all(math.isfinite(v) for v in (cx,cy,diameter)) or not(0<=cx<=1 and 0<=cy<=1 and 0<diameter<=1):raise ValueError('The circle settings aren’t valid.')
 part=req.get('cropPart','')
 if part not in PARTS or not(part.startswith('side') or part.startswith('cd')):raise ValueError('This correction is meant for round CD and vinyl images.')
 output=job_folder(req,'Crop');emit('destination',path=str(output))
 with Image.open(src) as raw:
  raw.load();icc=raw.info.get('icc_profile');dpi=raw.info.get('dpi');image=ImageOps.exif_transpose(raw).convert('RGBA')
  width,height=image.size;size=int(round(diameter*min(width,height)))
  if size<16:raise ValueError('The circle is too small. Choose a larger diameter.')
  left=int(round(cx*width-size/2));top=int(round(cy*height-size/2))
  if left<0 or top<0 or left+size>width or top+size>height:raise ValueError('The circle extends beyond the source image. Make it smaller or move it.')
  cropped=image.crop((left,top,left+size,top+size));alpha=np.array(cropped.getchannel('A'));centre=(size-1)/2;radius=(size-1)/2
  xx=np.arange(size,dtype=np.float64)[None,:]-centre
  for start in range(0,size,256):
   end=min(size,start+256);yy=np.arange(start,end,dtype=np.float64)[:,None]-centre
   edge=np.clip(radius+.5-np.hypot(xx,yy),0,1)
   alpha[start:end]=np.rint(alpha[start:end]*edge).astype(np.uint8)
   emit('progress',fraction=end/size if end<size else None,phase='Building round crop' if end<size else 'Saving image')
  cropped.putalpha(Image.fromarray(alpha));metadata=PngImagePlugin.PngInfo();metadata.add_text('sleeve_disc_cut','3')
  destination=output/(src.stem+'_cropped.png');temporary=output/'.crop.png'
  options={'pnginfo':metadata}
  if icc:options['icc_profile']=icc
  if dpi:options['dpi']=dpi
  cropped.save(temporary,**options)
  if fingerprint(src)!=expected:temporary.unlink();raise ValueError('The source image changed during processing; the previous version is kept.')
  os.replace(temporary,destination)
 files=[{'path':str(destination),'source':str(src),'part':part,'partial':False}]
 emit('outputs',files=files)
 (output/'Studio-processing.json').write_text(json.dumps({'action':'manualCrop','inputs':rows,'outputs':files,'circle':{'x':cx,'y':cy,'diameter':diameter},'pixel_box':[left,top,size,size]},indent=2))
 emit('complete',message='New round crop saved. Compare the previous and new version; also check the text along the edge.')


def clean_cd_dust(req, rows):
 """Make a new copy of an already processed CD, retaining its original geometry."""
 import scan_cd_dust
 if len(rows)!=1 or rows[0].get('part') not in ('cd','cd1','cd2') or rows[0].get('reference'):
  raise ValueError('Choose one processed CD.')
 row=rows[0]
 current=Path(row['path'])
 marked=req.get('action')=='cdSpot'
 original=current if marked else Path(req.get('dustSource') or row['path'])
 strength=req.get('cdDust','off')
 if strength!='off' and strength not in scan_cd_dust.PRESETS:
  raise ValueError('Choose a dust cleanup strength.')
 if original.suffix.lower()!='.png' or current.suffix.lower()!='.png' or not original.is_file():
  raise ValueError('The original processed CD PNG is required.')
 image=cv2.imread(str(original),cv2.IMREAD_UNCHANGED)
 if image is None or image.ndim!=3 or image.shape[2]!=4 or not numpy.any(image[:,:,3]==0):
  raise ValueError('Choose an already cropped CD PNG with transparency.')
 import scan_dpi
 dpi=scan_dpi.read(original) or 600
 if marked:
  before=req.get('sourceSignature')
  if not before or before!=fingerprint(current):
   raise ValueError('The CD image changed. Close the preview and open it again.')
  fixed,count=scan_cd_dust.remove_marked(image,req.get('dustStrokes'))
 else:
  fixed,count=scan_cd_dust.remove_dust(image,dpi,strength)
 output=job_folder(req,'CD dust cleanup');emit('destination',path=str(output))
 final=output/current.name
 if not count:shutil.copy2(original,final)
 else:scan_cd_dust.write_png(final,fixed,original)
 label=(f'CD spot cleanup: {len(req["dustStrokes"])} marks' if marked else
        'Original CD restored' if strength=='off' else f'CD dust cleanup ({strength}): {count} regions')
 f={'path':str(final),'source':row.get('source') or str(original),
    'dustSource':req.get('dustSource') if marked else str(original),
    'part':row['part'],'verdict':'GOOD','why':[],'choices':[],'scans':req.get('scans') or [],'applied':label}
 (output/'Studio-processing.json').write_text(json.dumps({'action':req['action'],'inputs':rows,'outputs':[f],
                                                          'dustStrength':strength,('markedPixels' if marked else 'regions'):count},indent=2))
 emit('outputs',files=[f])
 emit('complete',message=label,path=str(output))


def suggest_group_result(cmd, timeout):
 """Read the sorter’s progress and bound the whole job, including its OCR subprocesses."""
 global child
 child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
 process=child
 expired=threading.Event()
 def stop():
  expired.set()
  with contextlib.suppress(ProcessLookupError):os.killpg(process.pid,signal.SIGKILL)
 timer=threading.Timer(timeout,stop)
 timer.daemon=True
 timer.start()
 result=None
 try:
  for line in process.stdout:
   if line.startswith('SLEEVE_STEP '):
    emit('status',message=line[12:].strip().capitalize()+'…')
   elif line.startswith('{'):
    try:result=json.loads(line)
    except ValueError:pass
  process.wait()
 finally:
  timer.cancel()
  process.stdout.close()
  child=None
 if expired.is_set():raise subprocess.TimeoutExpired(cmd,timeout)
 return result if process.returncode==0 else None


def main():
 global CHECKING_AFTER_PROCESS
 req=json.loads(Path(sys.argv[1]).read_text());work=Path(sys.argv[1]).parent
 import cv2,PIL,numpy
 action=req.get('action')
 global TAG_SRGB;TAG_SRGB=action in ('scan','colour') and req.get('reflectionTreatment','off')=='off'
 if action=='releaseAdvice':
  import scan_release_advice as A
  def recognize_command(command):
   # Called from two threads at the same time: an own process each, not the shared 'child' (which the other thread
   # overwrote).
   process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
   OCR_CHILDREN.add(process)
   try:
    stdout,_=process.communicate(timeout=20)
    if process.returncode:raise ValueError('Text recognition failed')
    return stdout
   except subprocess.TimeoutExpired:
    os.killpg(process.pid,signal.SIGKILL);process.communicate();raise
   finally:OCR_CHILDREN.discard(process)
  emit('releaseAdvice',advice=A.advice(req,inputs(req),recognize_command));emit('complete',message='Release suggestions fetched.');return
 if action=='decide':facts_decide(req,work);return
 if action=='suggestGroups':
  # fill slots in advance by facts (barcode, Discogs sleeve photo, CD of 120 mm); the rest stays empty
  files=[r['path'] for r in req.get('inputs',[]) if not r.get('reference')]
  if not files:emit('complete',message='Drag the scans into the slots.');return
  cover_source='local cover photo' if req.get('processCover') else 'Discogs cover photo'
  emit('status',message=f'Sorting the scans into stacks: overlap, barcode, {cover_source}, record rim…')
  fmt_=str(req.get('format') or '');fmt_=fmt_ if fmt_ in ('cd','vinyl') else ''
  use={p:p for p in files}
  if is_cd(req):use=cd_readable(files)
  sorter=tool('scan_slots.py',req)
  packaging=['--'+req['packaging']] if sorter.name=='scan_cd.py' and req.get('packaging') in ('maxi','cardsleeve','digipak','digisleeve') else []
  reference=[]
  if sorter.name=='scan_cd.py' and (local_cover:=req.get('processCover')):
   reference=['--local-cover',cd_readable([local_cover])[local_cover]]
  cmd=[sys.executable,str(sorter),release_url(req['discogs']) if req.get('discogs') else '',fmt_,','.join(req.get('slots') or []),*reference,*packaging,*use.values()]
  try:res=suggest_group_result(cmd,120+45*len(files))
  except subprocess.TimeoutExpired:emit('complete',message='Automatic arrangement took too long.');return
  if res is None:emit('complete',message='No slots could be filled automatically.');return
  back={v:k for k,v in use.items()}
  groups=[dict(g,files=[back.get(f,f) for f in g.get('files',[])]) for g in res.get('groups',[])];emit('groups',groups=groups)
  slots=[g for g in groups if g['part']!='reference']
  references=sum(len(g['files']) for g in groups if g['part']=='reference')
  named=sum(g['part']!='unknown' for g in slots);loose=len(files)-sum(len(g['files']) for g in groups)
  reference_note='; 1 scan kept as reference' if references==1 else f'; {references} scans kept as references' if references else ''
  msg=(f"{len(slots)} slots made: {named} named on facts" + (f", {len(slots)-named} to name (choose the part)" if len(slots)>named else '') + reference_note + (f"; {loose} scans could not be read" if loose>0 else '') + '. Check them before processing.') if groups else 'No stacks made. Drag the scans into the slots.'
  emit('complete',message=msg);return
 if action=='releaseInfo':
  import scan_release as RI,scan_name as N
  emit('status',message='Fetching the release from Discogs…')
  info=RI.info(release_url(req.get('discogs','')))
  thumbs=[]
  for i,u in enumerate(info.get('images') or []):
   try:
    p=work/f'thumb{i}.jpg';p.write_bytes(N.fetch(u));thumbs.append(str(p))
   except Exception:pass
  info['thumbs']=thumbs
  emit('releaseInfo',info=info);emit('complete',message='Release loaded. Check the details.');return
 if action=='references':reference_photos(req,work);emit('complete',message='Reference photos loaded. Choose the right photo.');return
 if req.get('rerunPart'):req,_=earlier_facts(req)
 if is_cd(req) and action in ('scan','manualCrop'):
  use=cd_readable([str(Path(r['path']).expanduser().resolve()) for r in req.get('inputs',[])])
  req=dict(req,inputs=[dict(r,path=use[str(Path(r['path']).expanduser().resolve())]) for r in req.get('inputs',[])])
 rows=inputs(req)
 CHECKING_AFTER_PROCESS=action in ('scan','colour','namesApply','manualCrop','cdDust','cdSpot')
 if action=='scan':scan(req,rows,work)
 elif action=='colour':colour(req,rows,work)
 elif action=='manualCrop':manual_crop(req,rows,work)
 elif action in ('cdDust','cdSpot'):clean_cd_dust(req,rows)
 elif action=='namesPreview':names_preview(req,rows)
 elif action=='namesApply':names_apply(req,rows)
 elif action=='audit':
  audit_files(req,[{'path':row['path'],'source':row.get('source',''),'partial':row.get('partial',False)} for row in rows],'audit')
  emit('complete',message='File checks updated. Judge the images and names yourself in the final check.')
 else:raise ValueError('Unknown action.')
 if CHECKING_AFTER_PROCESS:
  audit_files(req,list(JOB_OUTPUTS.values()),action);CHECKING_AFTER_PROCESS=False
  completion=PENDING_COMPLETION or {'message':'Processing finished; visual check still open.'}
  if action=='scan' and completion.get('path') and ' NOT MADE:' not in completion.get('message','') and not STOPPED.is_set():
   from scan_checkpoint import FOLDER
   shutil.rmtree(Path(completion['path'])/FOLDER,ignore_errors=True)
  emit('complete',**completion)
if __name__=='__main__':
 try:main()
 except SystemExit:raise
 except BaseException as e:
  emit('error',message=str(e));emit('log',message=traceback.format_exc());sys.exit(1)
