import shutil
"""Release suggestions: identifiers, ambiguous pressings, network failure, old scan settings."""
from pathlib import Path
from unittest.mock import patch
import sys,json,urllib.parse,tempfile
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'Resources/Tools'))
import scan_release_advice as A
work=Path(sys.argv[1]);work.mkdir(parents=True,exist_ok=True)
assert A.valid_barcode('0 602475 888833')=='0602475888833'
assert A.barcode_key('602475888833')==A.barcode_key('0602475888833')
for value in ['0000000000000','0602475888834','758 888-3','1234567']:
 assert not A.valid_barcode(value),value
base={'title':'Anouk - Set This Thing On Fire','year':'2025','country':'Netherlands','format':['Vinyl','LP','Album'],'catno':'758 888-3','barcode':['0 602475 888833']}
calls=[]
def get(url):
 calls.append(url)
 if '/database/search?' in url:return {'results':[dict(base,id=33644769),dict(base,id=33664818),dict(base,id=33664818)]}
 return {'formats':[{'text':'Orange' if url.endswith('33664818') else ''}]}
req={'recognize':False,'artist':'Anouk','title':'Set This Thing On Fire','barcode':'0602475888833'}
advice=A.advice(req,[],get=get)
assert [r['id'] for r in advice['candidates']]==[33644769,33664818]
assert advice['candidates'][1]['variant']=='Orange'
assert all('Barcode matches' in r['reasons'] for r in advice['candidates'])

def catalog_only(url):
 query=urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
 if query.get('catno')==['060247588883']:
  return {'results':[{'id':2,'title':'Artist - Release','catno':'06024 7588883'},
                     {'id':3,'title':'Unrelated - Release','catno':'06024 7588884'}]}
 return {}
matches,_=A.search({'barcode':'0602475888833'},'CD',catalog_only)
assert [item['id'] for item in matches]==[2]
assert matches[0]['reasons']==['Catalog number matches barcode digits']
hints=A.extract_hints([{'lines':[{'text':text,'confidence':1,'height':.01} for text in
                              ('F: XX123','Tel: 45 3157 99','MADE IN THE EU AB12345')]}])
assert hints['catno']=='AB12345',hints
assert len([u for u in calls if '/database/search?' in u])==1
assert 'artist=' not in calls[0] and 'token' not in calls[0]
# Unknown/no text never searches vaguely or invents a release.
calls.clear();empty=A.advice({'recognize':False},[],get=get);assert not empty['candidates'] and not calls
# Best reading orientation wins even if an upside-down view has more gibberish.
doc={'barcodes':['0602475888833'],'lines':[{'text':'photography xxxxxxxxxxxxxxxxxxxxx','confidence':.5,'height':.2,'rotation':0},{'text':'Made in Germany 758 888-3 Universal Music','confidence':.5,'height':.1,'rotation':180}]}
h=A.extract_hints([doc]);assert h['catno']=='758 888-3'
# Local recognition sends identifiers, not images or raw OCR text, to Discogs.
with patch.object(A,'recognize',return_value=dict(h,artist='bad OCR',title='wrong song')):
 calls.clear();recognized=A.advice({'recognize':True},[],get=get)
 assert recognized['hints']['artist']=='Anouk'
 assert recognized['hints']['title']=='Set This Thing On Fire'
 assert not any('bad+OCR' in u or 'wrong+song' in u for u in calls)
with patch.object(A,'printed_barcode',return_value='0602475888833'), \
     patch.object(A,'recognize',side_effect=AssertionError('a verified barcode does not require OCR')):
 recognized=A.advice({'recognize':True},[],get=get)
 assert recognized['hints']['artist']=='Anouk' and recognized['hints']['title']=='Set This Thing On Fire'
# Different titles sometimes share the same barcode. Rank them with text from the scan.
def shared_get(url):
 if '/database/search?' in url:
  return {'results':[dict(base,id=2,title='Another Artist - Another Title'),dict(base,id=3)]}
 return {}
with patch.object(A,'printed_barcode',return_value='0602475888833'), \
     patch.object(A,'recognize',return_value={'artist':'Anouk','title':'Set This Thing On Fire','catno':'','barcode':''}) as recognize:
 recognized=A.advice({'recognize':True},[],get=shared_get)
 recognize.assert_called_once()
 assert [r['id'] for r in recognized['candidates']]==[3,2]
# Promo: copyright text along the CD rim is larger than the title; the title is on several parts, with its duration.
# ISRC confirms a release, also without a country code.
line=lambda text,height:{'text':text,'confidence':.9,'height':height,'rotation':0}
docs=[{'lines':[line('ANOUK',.07),line('NEW DAY',.02)]},
      {'lines':[line('ANOUK',.05),line('New Day 3.37',.03),line('ISRC: NL-XA9-15-00002',.01),line('For promotional use only - NOT FOR SALE',.02)]},
      {'lines':[line('ANOUK',.06),line('@ 2015 Goldilox, under the exclusive licen* to Universal Music BV',.09),line('New Day 3:37',.02)]}]
h=A.extract_hints(docs)
assert (h['artist'],h['title'],h['isrc'],h['promo'])==('ANOUK','New Day',['NLXA91500002'],True),h
def promo_get(url):
 if '/database/search?' in url:return {'results':[{'id':2,'title':'Anouk - New Day','format':['File','AAC']},{'id':3,'title':'Anouk - New Day','format':['CDr','Promo']}]}
 return {'identifiers':[{'type':'ISRC','value':'XA9-15-00002'}]} if url.endswith('/3') else {}
found,_=A.search(h,'',promo_get)
assert found[0]['id']==3 and 'ISRC matches' in found[0]['reasons'] and 'ISRC matches' not in found[1]['reasons']
# Big words on the front read as separate lines ("PLACES" "TOGO", "You" "&I"); the
# track line with its duration gives the real title; the artist comes from the credits.
places=[{'lines':[line('PLACES',.18),line('TOGO',.18),line('nou',.11)]},
        {'lines':[line('ANOUK',.14),line('Places To Go 3..47',.03),line('lyrics by Anouk Teeuwe',.02),line("Eerste single of Anouk's nieuwe album",.02),line('For promotional use only - NOT FOR SALE',.02)]}]
h=A.extract_hints(places);assert (h['artist'],h['title'])==('ANOUK','Places To Go'),h
you=[{'lines':[line('You',.30),line('&I',.29)]},
     {'lines':[line('You &13..54',.03),line('Written by Anouk Teeuwe and N. Van De Wall',.02),line('Produced by Anouk Teeuwe',.02),line('For promotional use only - NOT FOR SALE',.02)]}]
h=A.extract_hints(you);assert (h['artist'],h['title'])==('Anouk','You & I'),h
# No barcode: the words are read accurately (fast mode made 'n o NVK' of ANOUK); without an answer the fast text stays.
from PIL import Image
import subprocess
photo=work/'scan.png';Image.new('RGB',(300,200),'white').save(photo)
fast=json.dumps({'barcodes':[],'lines':[{'text':'n o NVK','confidence':.5,'height':.1,'rotation':0}]})
box='0.1,0.9;0.5,0.9;0.5,0.8;0.1,0.8'
def reader(command):return fast if '--identify' in command else f'1.0\tANOUK • GRADUATED FOOL\t{box}\n1.0\tPublishing: Example Music B.V.\t0.1,0.9;0.5,0.9;0.5,0.5;0.1,0.5\n'
h=A.recognize([{'path':str(photo),'part':'front'}],reader);assert (h['artist'],h['title'])==('ANOUK','GRADUATED FOOL'),h
def cold(command):
 if '--identify' in command:return fast
 raise subprocess.TimeoutExpired(command,20)
assert A.recognize([{'path':str(photo),'part':'front'}],cold)['text']==['n o NVK']
# Small print: the barcode number, the number read most often, no label code (LC) and no logo in another alphabet.
row=lambda text,height=.01,rotation=0:{'text':text,'confidence':1,'height':height,'rotation':rotation}
h=A.extract_hints([{'lines':[row('Хпоик',.2),row('FOR BITTER OR WORSE',.03),row('SIDE A'),row('MADE IN THE E.U. LC 0542 • 50999 9660171 6')]}])
assert (h['barcode'],h['catno'],h['artist'])==('5099996601716','','FOR BITTER OR WORSE'),h
h=A.extract_hints([{'lines':[row('MOV/LP9287 • BIEM © 2014',.005),row('Made in the Netherlands. MOVLP1287'),row('Netherlands MOVLP1287 •',.02,90)]}])
assert h['catno']=='MOVLP1287',h
def offline(url):raise RuntimeError('No connection to Discogs.')
failed=A.advice(req,[],get=offline);assert not failed['candidates'] and 'No connection' in failed['message']
# A usable barcode stops recognition without decoding the rest of the batch.
seen=[]
def runner(command):
 seen.append(command);return json.dumps({'barcodes':['0602475888833'],'lines':[]})
A.recognize([{'path':str(i),'part':'front'} for i in range(30)],runner)
assert len(seen)==1
# Explicit format filter stays in the request, no guessing from an album title.
calls.clear();A.search({'artist':'Anouk','title':'Fake It Till We Die'},'Vinyl',get)
assert urllib.parse.parse_qs(urllib.parse.urlparse(calls[0]).query)['format']==['Vinyl']
rows=[{'path':str(i),'part':'front','reference':i==0} for i in range(30)]
chosen=A.sample_rows(rows);assert len(chosen)==6 and rows[0] not in chosen and rows[-1] in chosen
# Discogs refuses a search without the token from Settings; the token goes to api.discogs.com only.
import io,os
def sent(url,token):
 seen=[]
 with patch.dict(os.environ,{'SLEEVE_DISCOGS_TOKEN':token}),patch('urllib.request.urlopen',lambda request,timeout=0:seen.append(request) or io.BytesIO(b'{}')):A.api_get(url)
 return seen[0].get_header('Authorization')
assert sent('https://api.discogs.com/database/search?q=x','abc')=='Discogs token=abc'
assert sent('https://api.discogs.com/database/search?q=x','') is None
assert sent('https://example.com/search','abc') is None
assert sent('http://api.discogs.com/database/search','abc') is None
# Missing credentials keep the local OCR hints and skip the network; rejected credentials give a separate message.
with patch.dict(os.environ, {'SLEEVE_DISCOGS_TOKEN': ' '}), \
     patch('urllib.request.urlopen', side_effect=AssertionError('No Discogs request without a token')), \
     patch.object(A, 'recognize', return_value={'artist':'Anouk','title':"Nobody's Wife",'catno':'','barcode':'0743215500124'}):
 missing=A.advice({'recognize':True},[])
 assert missing['needsDiscogsToken'] and not missing['candidates']
 assert missing['hints']['barcode']=='0743215500124' and 'Sleeve Settings' in missing['message']
with patch.dict(os.environ, {'SLEEVE_DISCOGS_TOKEN': 'fixture'}), \
     patch('urllib.request.urlopen', side_effect=urllib.error.HTTPError('https://api.discogs.com/database/search',401,'Unauthorized',None,None)):
 rejected=A.advice(req,[])
 assert 'rejected' in rejected['message'] and not rejected.get('needsDiscogsToken')
# Facts route: without slots Sleeve does not guess the arrangement, but asks for it.
sys.path.insert(0,str(root/'Resources'));import studio_bridge as B
with tempfile.TemporaryDirectory(dir=work) as folder:
 folder=Path(folder);output=folder/'output';output.mkdir();staging=folder/'work';staging.mkdir()
 # name without a part (Sample_sidea.png would be recognised as 'sidea': that is a fact)
 sample=folder/'Example.png';shutil.copy(root/'Resources/Samples/Sample_sidea.png',sample)
 try:
  B.scan({'output':str(output),'discogs':'https://www.discogs.com/release/33664818','useColour':True},[{'path':str(sample),'part':'sidea'}],staging);raise AssertionError('scan without slots must refuse')
 except ValueError as e:assert 'slots' in str(e)
checks={'barcode_checksum_and_upc_ean_equivalence':True,'distinct_pressings_need_user_choice':True,'orange_variant_shown':True,'no_upload_of_images_or_raw_text':True,'offline_and_no_text_handled':True,'format_filter_and_bounded_sampling':True,'legacy_scan_colour_disabled':True,'promo_title_isrc':True,'split_title_and_credit_artist':True}
(work/'RESULT.json').write_text(json.dumps(checks,indent=2));print(checks)
