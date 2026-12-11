"""Local bounded OCR + explicit Discogs release suggestions. No source image upload."""
import collections,concurrent.futures,json,math,os,re,subprocess,tempfile,urllib.error,urllib.parse,urllib.request
from pathlib import Path

UA='Sleeve/0.4.23 (+https://github.com/reprise-labs/sleeve)'

def normalized(value):return re.sub(r'[^a-z0-9]','',str(value).casefold())
def split_words(value):
 # AnoukUrbanSolitude -> Anouk Urban Solitude; repeated words once.
 words=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',str(value)).split();seen=[]
 for word in words:
  if word.casefold() not in [w.casefold() for w in seen]:seen.append(word)
 return ' '.join(seen)[:160]
def valid_barcode(value):
 value=re.sub(r'[\s-]','',str(value))
 if not value.isdigit() or len(value) not in (8,12,13,14) or len(set(value))==1:return ''
 check=(10-sum(int(d)*(3 if i%2==0 else 1) for i,d in enumerate(reversed(value[:-1])) )%10)%10
 return value if check==int(value[-1]) else ''
def barcode_key(value):
 value=valid_barcode(value);return value.zfill(14) if value else ''

def sample_rows(rows,limit=6):
 # Spread unclassified partial scans across the whole batch, then favour distinct parts.
 usable=[r for r in rows if not r.get('reference')]
 if len(usable)<=limit:return usable
 selected=[]
 for part in ('back','front','cd','sidea'):
  match=next((r for r in usable if r.get('part')==part),None)
  if match and match not in selected:selected.append(match)
 for i in [len(usable)-1,len(usable)//2,len(usable)//3,2*len(usable)//3,len(usable)//4,3*len(usable)//4]:
  if usable[i] not in selected:selected.append(usable[i])
 return selected[:limit]

BIG_TEXT=0.08     # part of the image height: large text (title/artist on the sleeve)
TRACK=re.compile(r'^(?:\d{1,2}[.)]?\s+)?(.+?)\s*\d{1,2}[.:,]{1,2}\d{2}\s*$')
DURATION=re.compile(r'\s*\d{1,2}[.:,]{1,2}\d{2}\s*$')   # "New Day 3.37" -> "New Day"
# ISRC of the recording (promos): "ISRC: NL-XA9-15-00002". Discogs cannot search for it, but often lists it with the
# release; then it confirms a candidate.
ISRC=re.compile(r'IS[RA]C\W*([A-Z]{2})\W?([A-Z0-9]{3})\W?(\d{2})\W?(\d{5})')
CREDITS=re.compile(r'^\s*(?:[@©℗]|\([cp]\))|\bis[ra]c\b|\bupc\b|\bean\b|^ed\.?:|licen[cs]|\bpub\w{2,8}ing\b|\b(?:b\.?v|n\.?v|ltd|gmbh)\b\W*$|promotional use|not for sale|\b(?:written|produced|mixed|published|engineered|recorded|mastered|arranged|programming|vocals|lyrics|music|distributed|marketed|manufactured|printed) by\b',re.I)


def printed_barcode(rows):
 """Decode a checksum-valid barcode from a bounded preview, independently of OCR."""
 import cv2
 import numpy as np
 from PIL import Image,ImageOps

 if not hasattr(cv2,'barcode_BarcodeDetector'):return ''
 detector=cv2.barcode_BarcodeDetector()
 detector.setDownsamplingThreshold(3000)
 sampled=sample_rows(rows)
 for tiles in (False,True):
  for row in sampled:
   try:
    with Image.open(row['path']) as source:
     source.draft('RGB',(3000,3000))
     scan=ImageOps.exif_transpose(source)
     width,height=scan.size
     if tiles:
      # On long cards the full preview can reduce the bars to single pixels.
      axis=max(width,height)
      if axis<=3000:continue
      starts=(0,axis//3,2*axis//3)
      spans=[(start,min(axis,start+axis//2)) for start in starts]
      boxes=[(0,a,width,b) if height>=width else (a,0,b,height) for a,b in spans]
     else:
      boxes=[(0,0,width,height)]
     for box in boxes:
      tile=scan.crop(box)
      tile.thumbnail((3400,3400) if tiles else (3000,3000))
      preview=np.asarray(tile.convert('L'))
      for image in (preview,cv2.rotate(preview,cv2.ROTATE_90_CLOCKWISE)):
       _,values,_,_=detector.detectAndDecodeWithType(image)
       codes={code for value in values if (code:=valid_barcode(value))}
       if len(codes)==1:return codes.pop()
   except (OSError,ValueError,cv2.error,Image.DecompressionBombError):continue
 return ''

def extract_hints(documents):
 lines={};barcodes=[];seen_in={};isrcs=[];phrases=[];timed=[];turned=[]
 for document in documents:
  for value in document.get('barcodes',[]):
   code=valid_barcode(value)
   if code and code not in barcodes:barcodes.append(code)
  rotations={}
  for row in document.get('lines',[]):
   text=re.sub(r'\s+',' ',row.get('text','')).strip()
   if float(row.get('confidence',0))<.35 or not text:continue
   rotations.setdefault(row.get('rotation',0),[]).append(dict(row,text=text))
  # Avoid treating four rotations of the same words as independent evidence.
  if not rotations:continue
  def reading_score(rows):
   text=' '.join(r['text'] for r in rows)
   words=len(re.findall(r"\b(?:the|and|of|to|in|on|for|music|records|made|exclusive|license|universal|netherlands|germany|vinyl|disc|reserved|all|rights|you|me|can|how|with)\b",text,re.I))
   # Text read upside down gives nonsense words (">lnONV", "3Mnoa"): digits inside letters or odd characters count
   # against.
   junk=len(re.findall(r"\S*(?:[A-Za-z]\d|\d[A-Za-z]|[<>|\[\]{}\\])\S*",text))
   return words*30-junk*15+sum(min(35,len(r['text']))*float(r.get('confidence',0)) for r in rows)
  best=max(rotations.values(),key=reading_score)
  turned+=[row for rows in rotations.values() if rows is not best for row in rows]
  # Read large loose words on one part together: "PLACES" + "TOGO", "You" + "&I".
  run=[]
  for row in best+[None]:
   if row is not None and float(row.get('height',0))>=BIG_TEXT and (not run or .8<=float(row['height'])/float(run[-1]['height'])<=1.25):
    run.append(row);continue
   if len(run)>1:phrases.append(' '.join(r['text'] for r in run))
   run=[row] if row is not None and float(row.get('height',0))>=BIG_TEXT else []
  # Track line with duration ("Places To Go 3..47", "You &13..54"): on a single this is the title.
  for row in best:
   text=re.sub(r'&\s*[1l|](?=\d[.:,])','& I ',row['text'])   # "You &13..54" = "You & I 3:54"
   m=TRACK.match(text)
   if m and sum(c.isalpha() for c in m[1])>=3:timed.append(m[1].strip())
  for row in best:
   text=row['text']
   # The number below the barcode is often in the small print too: "LC 0542 • 50999 9660171 6".
   for code in map(valid_barcode,[text]+re.findall(r'(?<!\d)\d{5} \d{7} \d(?!\d)',text)):
    if code and code not in barcodes:barcodes.append(code)
   key=text.casefold()
   if key not in lines or row.get('height',0)>lines[key].get('height',0):lines[key]=row
   for found in ISRC.findall(text.upper()):
    if ''.join(found) not in isrcs:isrcs.append(''.join(found))
   seen_in.setdefault(normalized(DURATION.sub('',text)),set()).add(id(document))
 ordered=sorted(lines.values(),key=lambda r:float(r.get('height',0)),reverse=True)
 clean=[r['text'] for r in ordered if len(r['text'])>=3 and not re.search(r'copyright|reserved|manufactur|photograph|art direction|graphic design|exclusive license|www\.|https?:|made in|stereo|side [abcd]|rpm|\bbiem\b|\bsdrm\b',r['text'],re.I) and sum(c.isalpha() for c in r['text'])>=3]
 clean=[s for s in clean if len(s)<=100 and not re.match(r'^\d{1,2}[.)]\s',s) and not CREDITS.search(s)][:16]
 # A drawn logo is read as letters of another alphabet (ANOUK -> "Хпоик"). On a sleeve in Latin letters that is no name.
 other=lambda s:re.search(r'[\u0370-\u04ff]',s) is not None
 if 2*sum(map(other,lines))<len(lines):clean=[s for s in clean if not other(s)]
 repeats=lambda s:len(seen_in.get(normalized(DURATION.sub('',s)),()))
 # Artist: the largest text that appears on more than one part (ANOUK on sleeve, back and CD), otherwise the largest;
 # loose edge text of a CD then does not count.
 artist=next((s for s in clean if repeats(s)>=2 and not DURATION.search(s)),clean[0] if clean else '')
 # "ANOUK • GRADUATED FOOL" on one line: artist and title.
 both=re.match(r'^(.{3,}?)\s+[•·–—-]\s+(.{3,})$',artist)
 # "& DOUWE BOB" / "feat. …" below the name belongs to the artist.
 partner=next((s for s in clean if re.match(r'^\s*(?:&|feat\.?|ft\.|with)\s',s,re.I) and normalized(s)!=normalized(artist)),'')
 if partner and normalized(partner) not in normalized(artist):artist=f'{artist} {partner.strip()}'
 options=[]
 for s in clean:
  s=DURATION.sub('',s)
  if normalized(s) and normalized(s)!=normalized(artist) and normalized(s) not in normalized(artist) and normalized(s) not in [normalized(o) for o in options]:options.append(s)
 # A title usually appears on several parts (sleeve, back, CD); a copyright or credit line does not. So repeated text
 # goes first, then size.
 title=max(options,key=lambda s:(repeats(s)>=2,repeats(s)),default='') if options else ''
 if both:artist,title=both[1].strip(),both[2].strip()
 # Title from the track line if it fits the large text on the sleeve (1 and I may be swapped): "PLACES TOGO" ~ "Places
 # To Go 3..47" -> "Places To Go".
 loose=lambda s:normalized(s).replace('1','i').replace('l','i')
 big=phrases+[r['text'] for r in ordered if float(r.get('height',0))>=BIG_TEXT]
 for track in timed:
  if any(loose(track)==loose(b) for b in big):
   title=re.sub(r'\s*&\s*',' & ',track).strip();break
 # Artist when in doubt (not repeated): the name that returns most often, in large text or in the credits ("by Anouk
 # Teeuwe", "Eerste single van Anouk").
 promo=any(re.search(r'promotional|promo only|not for sale',k) for k in lines)
 if promo and (repeats(artist)<2 or (normalized(artist) and normalized(artist) in normalized(title))):   # 'You' from 'You & I'
  everything=[k for k in lines]
  names=[r['text'] for r in ordered if float(r.get('height',0))>=BIG_TEXT and re.fullmatch(r'[A-Za-z][A-Za-z .&-]{3,30}',r['text'])]
  names+=re.findall(r'\bby\s+([A-Z][a-z]{3,})',' '.join(lines[k]['text'] for k in lines))
  whole=lambda n,e:re.search(r'\b'+re.escape(n.casefold())+r'\b',e) is not None
  scored=[(sum(whole(n,e) for e in everything),n) for n in names if normalized(n) and normalized(n) not in normalized(title) and n.casefold() not in ('music','universal','records','vinyl')]
  if scored:
   count,name=max(scored,key=lambda s:s[0])
   if count>=2 and normalized(name) not in normalized(artist):artist=name
 # A catalogue number is in the small print ("Made in the EU … MOVLP1572"). Large loose text that looks like one is
 # often a title or logo read the wrong way up (TOGETHER upside down -> JIH13901): small-print lines first, then the
 # smallest text.
 context=re.compile(r'made|music|universal|rights|reserved|licen|manufactur|distribut|netherlands|\beu\b|records|vinyl|℗|©',re.I)
 found=[]
 # Text around a round label is read in every direction, so small print counts from all of them.
 for row in ordered+[row for row in turned if context.search(row['text'])]:
  text=row['text']
  if re.match(r'^\s*(?:[A-Z]|tel(?:ephone|efax)?|fax|phone)\s*[:.]\s*',text,re.I):
   continue
  for expression in [r'\b[A-Z]{2,6}[ .-]?\d{3,9}(?:[-./]\d{1,3})?\b',r'\b\d{2,4}[ .-]\d{3,5}[ .-]\d{1,2}\b']:
   for candidate in re.findall(expression,text):
    if not valid_barcode(candidate) and not re.match(r'LC\W?\d{4,5}$',candidate):found.append((context.search(text) is None,float(row.get('height',0)),candidate))
 catalogs=[]
 # The number that was read most often: on a round label one reading can be wrong (MOVLP1287 -> LP9287).
 times=collections.Counter(f[2] for f in found)
 for _,_,candidate in sorted(found,key=lambda f:(f[0],-times[f[2]],f[1])):
  if candidate not in catalogs:catalogs.append(candidate)
 return {'artist':artist,'title':title,'barcode':barcodes[0] if barcodes else '', 'catno':catalogs[0] if catalogs else '', 'text':clean,'barcodes':barcodes[:4],'isrc':isrcs[:4],'promo':promo}

def read_accurately(path,helper,runner):
 """The text of one scan in all four directions, with the accurate text recognition; same rows as --identify. That one
 reads in fast mode: spaced or small letters became 'n o NV' and 'loruusllc ver5ion' (Everything 2002, ANOUK and
 EVERYTHING)."""
 from PIL import Image
 Image.MAX_IMAGE_PIXELS=None;lines=[]
 with tempfile.TemporaryDirectory() as folder:
  with Image.open(path) as source:
   source.draft('RGB',(2200,2200));small=source.convert('RGB')
  small.thumbnail((2200,2200))
  for degree in (0,90,180,270):
   turned=small.rotate(degree,expand=True) if degree else small
   name=str(Path(folder)/f'{degree}.png');turned.save(name,compress_level=1)
   width,height=turned.size
   for line in runner([str(helper),name,'--boxes']).splitlines():
    confidence,text,corners=line.split('\t')
    top,_,_,bottom=[[float(v) for v in corner.split(',')] for corner in corners.split(';')]
    # the height of the letters themselves: a line that stands on its side has a high box, but not large letters
    size=math.hypot((top[0]-bottom[0])*width,(top[1]-bottom[1])*height)/small.height
    lines.append({'text':text,'confidence':float(confidence),'height':size,'rotation':degree})
 return lines

def recognize(rows,runner=None):
 helper=Path(__file__).with_name('sleeve_ocr')
 if not helper.is_file():raise ValueError('The text recognizer is missing. You can fill in the search details yourself.')
 if runner is None:runner=lambda command:subprocess.run(command,capture_output=True,text=True,timeout=20,check=True).stdout
 # Barcode and catalogue number are often on one part scan of the back. So read all scans if needed (about 1 s per
 # scan), but stop at the first usable barcode. Artist and title still come from the sample.
 sampled=sample_rows(rows)
 order=sampled+[r for r in rows if not r.get('reference') and r not in sampled]
 documents=[];found=False
 for row in order:
  try:document=json.loads(runner([str(helper),row['path'],'--identify']))
  except (ValueError,OSError,subprocess.SubprocessError):document=None
  documents.append(document)
  found=bool(document) and any(valid_barcode(value) for value in document.get('barcodes',[]))
  if found:break
 # No barcode: then the words decide, so read them accurately. If that does not answer (macOS is still preparing it),
 # the fast text stays.
 if not found:
  for row,document in zip(sampled,documents):
   if not document:continue
   try:lines=read_accurately(row['path'],helper,runner)
   except subprocess.TimeoutExpired:break
   except (ValueError,OSError,subprocess.SubprocessError):continue
   if lines:document['lines']=lines
 hints=extract_hints([d for d in documents[:len(sampled)] if d])
 everything=extract_hints([d for d in documents if d])
 hints['barcodes']=everything['barcodes'];hints['barcode']=everything['barcode'];hints['isrc']=everything['isrc'];hints['promo']=everything['promo']
 if not hints['catno']:hints['catno']=everything['catno']
 return hints

def api_get(url):
 request=urllib.request.Request(url,headers={'User-Agent':UA})
 token=os.environ.get('SLEEVE_DISCOGS_TOKEN','').strip();address=urllib.parse.urlsplit(url)
 # Discogs refuses a search without a token; send it to Discogs only, also not along with a redirect.
 if token and address.scheme=='https' and address.netloc=='api.discogs.com':request.add_unredirected_header('Authorization',f'Discogs token={token}')
 try:
  with urllib.request.urlopen(request,timeout=8) as response:return json.load(response)
 except urllib.error.HTTPError as error:
  if error.code==429:raise RuntimeError('Discogs is receiving too many searches right now. Try again later.') from None
  if error.code in (401,403):raise RuntimeError('Discogs rejected the search. Check your personal access token in Sleeve Settings, or paste a Discogs release link.') from None
  raise RuntimeError('Discogs search is temporarily unavailable.') from None
 except (OSError,ValueError):raise RuntimeError('No connection to Discogs. You can keep the search details and search again later.') from None

def search(hints,format_filter='',get=api_get):
 terms={k:str(hints.get(k,'')).strip()[:160] for k in ('artist','title','barcode','catno')}
 terms['barcode']=valid_barcode(terms['barcode'])
 isrcs=[str(code) for code in hints.get('isrc',[]) if str(code).strip()][:4]
 common={'type':'release','per_page':20}
 if format_filter in ('Vinyl','CD'):common['format']=format_filter
 # The barcode first; if it gives nothing (or there is none), then catalogue number and text together: a misread
 # catalogue number must not push the text aside.
 queries=[]
 if terms['catno']:queries.append(dict(common,catno=terms['catno']))
 if terms['artist'] or terms['title']:
  queries.append(dict(common,**({'artist':terms['artist']} if terms['artist'] else {}),**({'release_title':terms['title']} if terms['title'] else {})))
  # Logos often read as one word (AnoukUrbanSolitude): also search freely, with the words split.
  for free in (split_words(terms['artist']),split_words(' '.join(t for t in (terms['artist'],terms['title']) if t))):
   if free and dict(common,q=free) not in queries:queries.append(dict(common,q=free))
 if not queries and not terms['barcode']:return [],'Enter an artist and title, barcode or catalog number.'
 results={};problems=[]
 def run(query):
  try:
   for row in get('https://api.discogs.com/database/search?'+urllib.parse.urlencode(query)).get('results',[]):
    rid=row.get('id')
    if isinstance(rid,int) and rid>0:results[rid]=row
  except RuntimeError as error:problems.append(str(error))
 barcode_body=terms['barcode'][:-1] if len(terms['barcode'])>=12 else ''
 if terms['barcode']:run(dict(common,barcode=terms['barcode']))
 if not results and barcode_body:
  run(dict(common,catno=barcode_body))
  results={rid:row for rid,row in results.items() if normalized(row.get('catno',''))==barcode_body}
 if not results:
  for query in queries[:3]:run(query)
 def evidence(row):
  reasons=[];score=0
  if terms['barcode'] and any(barcode_key(code)==barcode_key(terms['barcode']) for code in row.get('barcode',[])):
   score+=100;reasons.append('Barcode matches')
  elif barcode_body and normalized(row.get('catno',''))==barcode_body:
   score+=80;reasons.append('Catalog number matches barcode digits')
  if terms['catno'] and normalized(terms['catno'])==normalized(row.get('catno','')):score+=60;reasons.append('Catalog number matches')
  title=normalized(row.get('title',''))
  if terms['artist'] and normalized(terms['artist']) in title:score+=15;reasons.append('Artist matches')
  if terms['title'] and normalized(terms['title']) in title:score+=20;reasons.append('Title matches')
  if hints.get('promo') and 'Promo' in row.get('format',[]):score+=10;reasons.append('Promo release, as on the scan')
  return score,reasons
 ranked=sorted(results.values(),key=lambda r:(-evidence(r)[0],r['id']))[:5]
 def convert(row):
  detail={}
  try:detail=get(f"https://api.discogs.com/releases/{row['id']}")
  except RuntimeError:pass
  formats=detail.get('formats',[])
  variant=' · '.join(str(f.get('text','')) for f in formats if f.get('text'))
  reasons=evidence(row)[1]
  listed=normalized(' '.join(str(i.get('value','')) for i in detail.get('identifiers',[]))+' '+str(detail.get('notes','')))
  # Sometimes entered without country code (Hold Me: "XA9-15-00001").
  if any(normalized(code)[2:] in listed for code in isrcs):reasons=reasons+['ISRC matches']
  return {'id':row['id'],'title':str(row.get('title','')),'year':str(row.get('year','')),'country':str(row.get('country','')),'format':', '.join(map(str,row.get('format',[]))),'catno':str(row.get('catno','')),'variant':variant,'url':f"https://www.discogs.com/release/{row['id']}",'reasons':reasons or ['Found with these search details']}
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:candidates=list(pool.map(convert,ranked))
 candidates.sort(key=lambda c:'ISRC matches' not in c['reasons'])   # stable: otherwise the order of the evidence
 message='Check format, color and country before choosing a release.' if candidates else (problems[0] if problems else 'No matching releases found. Check the recognized search details.')
 if candidates and problems:message+=' Some of the searches didn’t succeed.'
 return candidates,message

def advice(req,rows,runner=None,get=api_get):
 read_scans=req.get('recognize',True)
 needs_token=get is api_get and not os.environ.get('SLEEVE_DISCOGS_TOKEN','').strip()
 format_filter=req.get('format','')
 barcode=printed_barcode(rows) if read_scans else ''
 candidates=[]
 code_reasons=('Barcode matches','Catalog number matches barcode digits')
 if barcode:
  hints=extract_hints([{'barcodes':[barcode]}])
  if not needs_token:
   matches,message=search(hints,format_filter,get)
   exact=[candidate for candidate in matches if any(reason in candidate['reasons'] for reason in code_reasons)]
   # A barcode can be reused for another title. Let the scan text distinguish those releases.
   if len({normalized(candidate['title']) for candidate in exact})==1:
    candidates=exact
 if not candidates and not (needs_token and barcode):
  hints=recognize(rows,runner) if read_scans else {k:req.get(k,'') for k in ('artist','title','barcode','catno')}
  if barcode:hints['barcode']=barcode
 if needs_token:
  return {'hints':hints,'candidates':[],'message':'Add a Discogs token in Sleeve Settings to search.',
          'needsDiscogsToken':True}
 if not candidates:
  candidates,message=search(hints,format_filter,get)
 reasons=code_reasons+('Catalog number matches','ISRC matches')
 if read_scans and any(reason in c['reasons'] for c in candidates for reason in reasons):
  hints['artist']='';hints['title']=''     # certain hit: show no misread text
 barcode_hits=[c for c in candidates if c['catno'] and any(reason in c['reasons'] for reason in code_reasons)]
 if read_scans and barcode_hits and len({normalized(c['catno']) for c in barcode_hits})==1:
  hints['catno']=barcode_hits[0]['catno']  # catalogue number of the release itself, not a misread title
 sure=[c for c in candidates if any(reason in c['reasons'] for reason in reasons)]
 if read_scans and sure and len({c['title'] for c in sure})==1:
  artist,separator,title=sure[0]['title'].partition(' - ')
  if separator:hints['artist']=artist;hints['title']=title
 return {'hints':hints,'candidates':candidates,'message':message}
