"""Source checks must reject real damage without aliasing native scan detail."""
from pathlib import Path
import sys,json
import cv2 as cv,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_facts as facts
import scan_stitch as stitch
import scan_final_check as final
import scan_window_detail as detail
from scan_paper_light import agreement,preserve_white,paper_samples
from scan_seam_probe import write_source_evidence
cv.setNumThreads(2)
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)

# Remembered source identity survives a filename change, never changed pixels
# or ambiguous duplicates. The files need not decode: this tests identity only.
import hashlib
chosen=root/'renamed-detail';chosen.mkdir(exist_ok=True)
front=chosen/'front.tif';front.write_bytes(b'original cover')
donor=chosen/'detail.tif';donor.write_bytes(b'original detail')
config={'front_sources':{front.name:hashlib.sha256(front.read_bytes()).hexdigest()},
        'window_detail':str(donor),'detail_sha256':hashlib.sha256(donor.read_bytes()).hexdigest()}
(chosen/'.sleeve-detail-scans.json').write_text(json.dumps(config))
assert detail.remembered_detail([str(front)])==str(donor)
renamed=chosen/'new filename.tif';donor.rename(renamed)
assert Path(detail.remembered_detail([str(front)])).resolve()==renamed.resolve()
duplicate=chosen/'duplicate.tif';duplicate.write_bytes(renamed.read_bytes())
assert detail.remembered_detail([str(front)]) is None
duplicate.unlink();renamed.write_bytes(b'changed detail')
assert detail.remembered_detail([str(front)]) is None
renamed.write_bytes(b'original detail');front.write_bytes(b'changed cover')
assert detail.remembered_detail([str(front)]) is None

# A larger printed ring cannot erase a separately observed standard spindle
# opening. A genuinely enlarged aperture, absent evidence or an existing
# normal-size fit must retain the previous measurement.
spindle=np.full((400,400,3),50,np.uint8)
cv.circle(spindle,(200,200),36,(210,210,210),-1)
cv.circle(spindle,(200,200),60,(250,250,250),7)
assert facts.supported_standard_hole(spindle,200,200,36,60,10,1)
assert not facts.supported_standard_hole(None,200,200,36,36,10,1)
assert not facts.supported_standard_hole(None,200,200,36,41,10,1), 'overlapping edge measurements must preserve the worn opening'
assert not facts.supported_standard_hole(spindle,200,200,36,60,10,.4)
large=np.full((400,400,3),50,np.uint8)
cv.circle(large,(200,200),60,(210,210,210),-1)
assert not facts.supported_standard_hole(large,200,200,36,60,10,1)
assert facts.supported_standard_hole(255-spindle,200,200,36,60,10,1)
print('Direct spindle-edge evidence beats a printed ring; enlarged or unproven openings stay unchanged.')

# OpenCV's windowed phase measurement mutates its inputs. Later source checks
# must still see the original image, even after several overlapping windows.
test_gray=np.full((192,192),250,np.uint8)
cv.line(test_gray,(12,96),(180,96),30,2)
cv.line(test_gray,(96,12),(96,180),50,2)
test_color=cv.cvtColor(test_gray,cv.COLOR_GRAY2BGR)
test_best=np.zeros(test_gray.shape,np.uint8);test_best[:,96:]=1
test_masks={k:np.ones(test_gray.shape,bool) for k in (0,1)}
real_phase=cv.phaseCorrelate;real_lines=stitch.seam_line_conflicts
phase_calls=[]
def counted_phase(*args):
    phase_calls.append(True)
    return real_phase(*args)
def intact_source_lines(grays,*args):
    assert all(np.array_equal(g,test_gray) for g in grays), 'Measurement overwrote source observations'
    return []
try:
    cv.phaseCorrelate=counted_phase;stitch.seam_line_conflicts=intact_source_lines
    stitch.stitch_quality({0:test_color,1:test_color},test_masks,[0,1],test_best,
                         192,192,1,np.ones(test_gray.shape),12)
    assert phase_calls, 'Regression test must exercise the windowed measurement'
finally:
    cv.phaseCorrelate=real_phase;stitch.seam_line_conflicts=real_lines

# Genuine dark rim segments survive dense measurement, at different native dpi.
for ppm in (6.,12.,24.):
 n=round(64*ppm);y,x=np.mgrid[:n,:n];r=np.hypot(x-(n-1)/2,y-(n-1)/2)
 depth=(n/2-r)/ppm;theta=np.degrees(np.arctan2(y-(n-1)/2,x-(n-1)/2))%360
 values=np.clip(180+8*np.sin(depth*2*np.pi/.16),0,255).astype('uint8')
 im=cv.cvtColor(values,cv.COLOR_GRAY2BGRA);im[:,:,3]=np.where(depth>=0,255,0)
 original=im.copy();mask=(depth>=.3)&(depth<=1.3)&(theta>=30)&(theta<60)
 im[mask,:3]=np.maximum(0,im[mask,:3].astype(int)-24)
 measures=dict(facts.vinyl_edge_tone(im,ppm,True)['sectors'])
 assert measures[45]>=18,(ppm,measures)
 assert np.array_equal(im[:,:,3],original[:,:,3])
 # Missing material must not count as evidence of a clean edge.
 im[:,:,3]=0
 assert facts.vinyl_edge_tone(im,ppm,True)['sectors']==[]

# Native raster aliasing is suppressed before comparing with area-reduced scans.
h=w=420;y,x=np.mgrid[:h,:w]
gray=(190+45*np.sin(x*2*np.pi/3.3)*np.cos(y*2*np.pi/3.7)).astype('uint8')
gray[150:180,60:360]=30
native=cv.cvtColor(gray,cv.COLOR_GRAY2BGRA)
factor=3;reference=cv.resize(native,(140,140),interpolation=cv.INTER_AREA)
yy,xx=np.mgrid[18:110,18:110].astype('float32');sx=(xx+.5)*factor-.5;sy=(yy+.5)*factor-.5
T=np.array([[factor,0,0],[0,factor,0]],float)
observed=stitch.sample_analysis_patch(native,sx,sy,T)
expected=reference[18:110,18:110]
point=cv.remap(native,sx,sy,cv.INTER_LINEAR)
error=lambda a:np.mean(abs(a[:,:,:3].astype(float)-expected[:,:,:3]))
assert error(observed)<3 and error(point)>10
broken=native.copy();broken[150:180,60:360,:3]=190
lost=stitch.sample_analysis_patch(broken,sx,sy,T)
assert abs(lost[36,30,:3].mean()-observed[36,30,:3].mean())>100

# Fractional registration keeps the same contrast and residual limits. A real
# missing stroke or loss of sharpness is still rejected after registration.
shape=np.full((65,65),220,np.float32)
cv.circle(shape,(32,32),17,40,4);cv.line(shape,(14,46),(50,46),40,3)
shape=cv.GaussianBlur(shape,(0,0),2)
shifted=cv.warpAffine(shape,np.float32([[1,0,.45],[0,1,-.45]]),(65,65),borderMode=cv.BORDER_REFLECT)
assert stitch.faithful_source_patch(shifted,shape,4)
shifted[10:30,10:54]=220
assert not stitch.faithful_source_patch(shifted,shape,4)
assert not stitch.faithful_source_patch(cv.GaussianBlur(shape,(0,0),5),shape,4)

# Every exact quarter turn maps source pixels to cv.rotate's actual destination.
scene=np.arange(35).reshape(5,7).astype('uint8')
for degrees in (0,90,180,270):
 rotated=np.rot90(scene,-degrees//90)
 matrix=final.quarter_turn_matrix(scene.shape,degrees)
 for y in range(5):
  for x in range(7):
   X,Y,_=np.rint(matrix@[x,y,1]).astype(int)
   assert rotated[Y,X]==scene[y,x]
try:final.quarter_turn_matrix(scene.shape,89.9)
except ValueError:pass
else:raise AssertionError('Uncertain geometry must not approve observations')

# A replaced detail needs native source agreement; a boundary, altered line,
# missing alpha or moved source cannot be cleared by the old observations.
y,x=np.mgrid[:200,:220];donor=np.uint8((x*7+y*11)%180+30)
donor=cv.cvtColor(donor,cv.COLOR_GRAY2BGR);path=root/'donor.png';cv.imwrite(str(path),donor)
image=cv.cvtColor(donor,cv.COLOR_BGR2BGRA)
meta={'source':str(path),'source_to_final_px':np.eye(3).tolist(),
      'window_corners_px':[[0,0],[219,0],[219,199],[0,199]],'quarter_turn_clockwise':0}
assert detail.verified_final_points(image,meta,[[100,100],[2,2]],[15,15]).tolist()==[True,False]
assert detail.verified_final_points(image[:,:,:3],meta,[[100,100]],[15])[0]
damaged=image.copy();damaged[90:110,99:102,:3]=255
assert not detail.verified_final_points(damaged,meta,[[100,100]],[15])[0]
damaged=image.copy();damaged[100,100,3]=0
assert not detail.verified_final_points(damaged,meta,[[100,100]],[15])[0]
assert not detail.verified_final_points(image,{},[[100,100]],[15])[0]
projective=np.array([[1.005,.007,8.3],[-.004,.998,6.7],[.00001,-.00002,1.]])
warped=cv.warpPerspective(donor,projective,(240,220),flags=cv.INTER_CUBIC)
warped=cv.cvtColor(warped,cv.COLOR_BGR2BGRA)
projected=dict(meta,source_to_final_px=projective.tolist(),
               window_corners_px=cv.perspectiveTransform(np.float32(meta['window_corners_px'])[:,None,:],projective)[:,0].tolist())
assert detail.verified_final_points(warped,projected,[[110,110]],[15])[0]

# Recheck only clears an old warning when the final pixels supply proof.
folder=root/'proof';folder.mkdir(exist_ok=True)
patch=np.full((47,47),220,np.float32);cv.circle(patch,(23,23),14,40,4)
points=np.array([[100,100,True,False,-1,-1]])
write_source_evidence(folder,{(0,1):points},{(0,1):[patch]},np.eye(3)[:2],12,{0:'a.tif',1:'b.tif'})
canvas=np.full((200,200,4),220,np.uint8);canvas[:,:,3]=255
canvas[77:124,77:124,:3]=patch[:,:,None]
why=['other uncertainty',final.PREFIX+' a.tif / b.tif (1 unconfirmed locations)']
checked,report=final.recheck(canvas,folder,np.eye(3),why)
assert checked==['other uncertainty'] and report['checked_observations']==1
checked,report=final.recheck(canvas[:,:,:3],folder,np.eye(3),why)
assert checked==['other uncertainty'] and report['checked_observations']==1
canvas[:,:,:3]=220
checked,report=final.recheck(canvas,folder,np.eye(3),why)
assert len(checked)==2 and report['pairs'][0]['unconfirmed']==1
checked,report=final.recheck(canvas,root/'absent',np.eye(3),why)
assert checked==why and report is None
print('Source checks passed: dense rim, native raster, geometry, final source evidence and real damage.')


# A measured white endpoint constrains exposure correction without replacing
# source colors. Dark ink and colored artwork keep their fitted correction.
a=np.full((100,120,3),250,np.float32);a[30:50,40:80]=[30,80,150]
m=np.ones(a.shape[:2],bool)
assert agreement([a,a],[m,m],4) is not None
assert agreement([a,a*.7],[m,m],4) is None
assert agreement([a],[m],4) is None
ramp=np.repeat(np.arange(256,dtype=np.float32)[None,:,None],3,axis=2)
for gain in (.8,.94,1.06,1.2):
 fitted=ramp*gain;restored=preserve_white(ramp,fitted,[255,255,255])
 assert np.all(restored>=np.minimum(ramp,fitted)-1e-4)
 assert np.all(restored<=np.maximum(ramp,fitted)+1e-4)
 assert np.all(np.diff(restored[0,:,0])>=0)
 assert np.array_equal(restored[:,:128],fitted[:,:128])
 assert np.array_equal(restored[:,-1],ramp[:,-1])
colored=np.full((10,10,3),[50,140,245],np.float32)
assert np.array_equal(preserve_white(colored,colored*.9,[253,254,255]),colored*.9)
print('Observed paper white retained; fitted midtones, ink, color and ordering preserved.')

# Numbered track rows include leading zeros. Coarse readable text by itself
# cannot approve a label whose track rows could not actually be levelled.
import scan_upright as upright
from unittest.mock import patch,mock_open
import io,contextlib
track={'text':'01 RUN AWAY TOGETHER','box':(300,600,800,650),'height':50,'width':500}
assert upright.numbered_track_lines([track],(1000,1000,3))==[track]
for how,expected in [('none','DOUBT'),('tracklist (5 lines)','GOOD')]:
 captured=io.StringIO()
 with patch.object(sys,'argv',['scan_upright','unused','--disc','--words','unused.json']),patch('builtins.open',mock_open(read_data='[]')),patch.object(upright,'disc_angle',return_value=(0,{0:80,180:0},['level: '+how])),contextlib.redirect_stdout(captured):
  upright.main()
 assert json.loads(captured.getvalue())['verdict']==expected
print('Leading-zero tracks level correctly; unlevelled labels stay uncertain.')

# A short OCR word error must not discard an otherwise corroborated phrase.
# Wrong/missing words, a single brand name and conflicting directions remain
# uncertain. These are observed OCR strings, never album-specific code paths.
first={0:[],90:[', 3SIIOM tIo t131118 yO'],180:[],270:['FOR BITTER OR WORSE']}
second={0:[],90:['3SIIOM tio t131118 yO'],180:[],270:['ok BITTER OR WORSE']}
assert upright.corroborated_short_text(first,second)['rotate_clockwise']==270
assert upright.corroborated_short_text({0:['ANOUK']},{0:['ANOUK']}) is None
assert upright.corroborated_short_text({0:['FOR BITTER OR WORSE']},
                                     {0:['NOT BETTER AND WORSE']}) is None
assert upright.corroborated_short_text({0:['FOR BITTER OR WORSE'],90:['A BRIGHTER FUTURE']},
                                     {0:['ok BITTER OR WORSE'],90:['A BRIGHTER FUTURE']}) is None
assert upright.corroborated_short_text({0:['A BRIGHTER FUTURE']},
                                     {0:['A BRIGHTER FUTURE']})['rotate_clockwise']==0
print('Short phrase agreement survives a small OCR error; ambiguity remains uncertain.')

# Independent straight rows can establish a label baseline without a tracklist.
# Use real raster text at a known angle, including a conflicting layout.
def text_rows(angles, centers):
 canvas=np.full((1240,1240,3),240,np.uint8);lines=[]
 for i,(angle,cy) in enumerate(zip(angles,centers)):
  text='ARCHIVE TEXT ROW %02d'%i
  tile=np.full((120,800,3),240,np.uint8)
  cv.putText(tile,text,(45,75),cv.FONT_HERSHEY_SIMPLEX,1.5,(20,20,20),2,cv.LINE_AA)
  tile=cv.warpAffine(tile,cv.getRotationMatrix2D((400,60),angle,1),(800,120),borderValue=(240,240,240))
  yy,xx=np.where(tile[:,:,0]<120);x0,x1=xx.min()+220,xx.max()+221;y0,y1=yy.min()+cy-60,yy.max()+cy-59
  canvas[cy-60:cy+60,220:1020]=tile
  lines.append({'text':text,'box':(x0,y0,x1,y1),'width':x1-x0,'height':y1-y0,'direction':0})
 return canvas,lines
view,rows=text_rows([2.5]*4,[400,500,600,700])
measured=upright.parallel_label_text(view,rows)
assert measured and abs(measured[0]+2.5)<.2 and measured[1]>=3,measured
assert upright.parallel_label_text(view,rows[:2]) is None
assert upright.parallel_label_text(view,[rows[0]]*3) is None
view,rows=text_rows([2.5]*3+[-2.5]*3,[200,300,400,760,860,960])
assert upright.parallel_label_text(view,rows) is None
# A circular rim's diagonal fragments must not pass an axis-aligned centre box.
view=np.full((1240,1240,3),240,np.uint8);rows=[]
for degrees in (38,45,52):
 tile=np.full((100,100,3),240,np.uint8)
 cv.putText(tile,'PUBLIC',(25,55),cv.FONT_HERSHEY_SIMPLEX,.4,(20,20,20),1,cv.LINE_AA)
 tile=cv.warpAffine(tile,cv.getRotationMatrix2D((50,50),45,1),(100,100),borderValue=(240,240,240))
 yy,xx=np.where(tile[:,:,0]<120)
 x=round(620+590*np.cos(np.radians(degrees)));y=round(620+590*np.sin(np.radians(degrees)))
 view[y-50:y+50,x-50:x+50]=np.minimum(view[y-50:y+50,x-50:x+50],tile)
 rows.append({'text':'PUBLIC','box':(xx.min()+x-50,yy.min()+y-50,xx.max()+x-49,yy.max()+y-49),'width':46,'height':10,'direction':45})
assert upright.parallel_label_text(view,rows) is None
# Widely separated pieces of a single sloping title are one baseline, too.
pieces=[{'text':'PUBLIC','box':(x,500+x*np.tan(np.radians(4)),x+70,515+(x+70)*np.tan(np.radians(4))),
         'width':70,'height':15,'direction':4} for x in (180,500,820)]
with patch.object(upright,'line_angle',return_value=4):
 assert upright.parallel_label_text(np.zeros((1240,1240,3),np.uint8),pieces) is None
with patch.object(upright,'label_lines',return_value=pieces),patch.object(upright,'numbered_track_lines',return_value=[]),patch.object(upright,'parallel_label_text',return_value=(4.,3)):
 assert upright.level_label(np.zeros((1240,1240,3),np.uint8),0,[])[1]=='none'
with patch.object(upright,'label_lines',side_effect=[[track],[]]),patch.object(upright,'line_angle',return_value=.5),patch.object(upright,'parallel_label_text',side_effect=AssertionError('Must preserve established track rows')):
 angle,how=upright.level_label(np.zeros((1000,1000,3),np.uint8),0,[])
 assert angle==359.5 and how=='tracklist (1 lines)'
print('Parallel text baselines measured; sparse, duplicate and competing rows rejected; track results preserved.')

# Ink must not turn the measured paper color gray at the inspection scale.
# Nor may independent channel maxima invent white from a colored mosaic.
page=np.full((16,20,3),251,np.float32);page[::2,::2]=30
sample,mask=paper_samples(page,np.ones(page.shape[:2],bool),20,16)
assert np.all(sample==251) and mask.all()
mosaic=np.zeros((16,20,3),np.float32)
for c in range(3):mosaic[c::3,:,c]=255
sample,_=paper_samples(mosaic,np.ones(mosaic.shape[:2],bool),20,16)
assert np.all(sample.min(2)==0)
print('Paper sampling keeps observed pixel colors and separates ink from white paper.')

clipped,_=paper_samples(np.full((8,8,3),270,np.float32),np.ones((8,8),bool),8,8)
assert clipped.max()==255

# Review tiles retain exact source and export pixels and locate a seam from its scan outline.
from PIL import Image
from scan_review_tiles import make_tiles
from scan_seam_probe import write_seam_diagnostics
review = root/'pixel-review'
review.mkdir(exist_ok=True)
native = np.random.default_rng(42).integers(0, 256, (620, 740, 3), dtype=np.uint8)
review_source = review/'original.png'
review_export = review/'export.png'
Image.fromarray(native).save(review_source)
Image.fromarray(native[40:560, 60:660]).save(review_export)
bgr = cv.cvtColor(native[40:560, 60:660], cv.COLOR_RGB2BGRA)
outline = {'scan': review_source.name, 'corners': [[-60, -40], [680, -40], [680, 580], [-60, 580]]}
seams = write_seam_diagnostics(review, 'front', bgr,
                               [((300, 240), 'Measured seam', review_source.name, 'other.tif')],
                               600, [outline])
samples = make_tiles(review_export, [review_source, review/'unavailable.tif'], review, False, seams)
assert len(samples) == 9
first, seam = samples[0], samples[-1]
assert np.array_equal(np.asarray(Image.open(review/first['output'])), native[40:328, 60:348])
assert seam['seam'] and seam['sourceName'] == review_source.name
assert np.allclose(seam["sourcePoint"], [144, 144], atol=.05)
assert np.array_equal(np.asarray(Image.open(review/seam['source'])), native[136:424, 216:504])

# A straight, source-supported repair must recover print without shifting
# any existing pixels. Blank paper and uncovered pixels veto the extension.
from scan_vinyl_booklet import corroborate_booklet_audit, printed_extension, safe_extension
from unittest.mock import patch
import scan_vinyl_booklet as booklet

ppm = 12.
length = 360
positions = np.arange(3, length - 3, 2)
distance = np.full(len(positions), -7.)
present = np.ones(len(positions), bool)
line = (positions, distance, present, np.zeros(len(positions)), distance, np.zeros(len(positions)))
assert safe_extension(line, length, ppm) == 5
no_centre = present.copy()
no_centre[70:100] = False
assert safe_extension((positions, distance, no_centre, *line[3:]), length, ppm) == 0

sheet = np.full((80, 380, 4), 254, np.uint8)
yy, xx = np.indices(sheet.shape[:2])
sheet[:, :, :3] = 100 + 65 * ((yy + xx) % 4 < 2)[:, :, None]
mapping = np.float64([[1, 0, 7], [0, 1, 18], [0, 0, 1]])
export = sheet[18:75, 7:367, :3].copy()
extension = printed_extension(sheet, export, mapping, 5, ppm)
assert np.array_equal(extension, sheet[13:18, 7:367, :3])
assert printed_extension(sheet, 255 - export, mapping, 5, ppm) is None
sheet[15, 15, 3] = 0
assert printed_extension(sheet, export, mapping, 5, ppm) is None
blank = np.full_like(sheet, 255)
assert printed_extension(blank, blank[18:75, 7:367, :3], mapping, 5, ppm) is None

# The same usable strip must be refused when the independent cut audit
# reports only an unmeasured zone. The previous good crop must stay intact.
sheet[15, 15, 3] = 254
stitched = root/'booklet-stitch.png'
cv.imwrite(str(stitched), sheet)
stitched.with_suffix('.png.scans.json').write_text('{}')
with patch.object(booklet, 'is_large_sheet', return_value=True), \
     patch.object(booklet, 'source_faces', return_value={0: line}), \
     patch.object(booklet, 'observations', return_value=(object(), None)), \
     patch.object(booklet, 'assessment', return_value={'findings': [], 'unmeasured': [{'side':'top'}]}) as assess:
    unchanged, repair = booklet.recover_booklet_edge(export, stitched, ['a.tif','b.tif'],
                                                     np.linalg.inv(mapping), ppm*25.4)
    assert unchanged is export and repair is None
    assess.return_value = {'findings': [{'kind':'missing_paper', 'turn':0}]}
    fixed, repair = booklet.recover_booklet_edge(export, stitched, ['a.tif','b.tif'],
                                                np.linalg.inv(mapping), ppm*25.4)
assert repair['pixels'] == 5 and np.array_equal(fixed[5:], export)

section = dict(side='top', span_px=[40, 260], coverage=0.)
audit = dict(status='unmeasured', findings=[], unmeasured=[section])
assert corroborate_booklet_audit(audit, {'top': line}, ppm) == audit
shallow = (positions, distance + 2, present, *line[3:])
assert corroborate_booklet_audit(audit, {'top': shallow}, ppm)['status'] == 'verified'
with_loss = dict(audit, status='conflict', findings=[{'kind': 'missing_paper'}])
assert corroborate_booklet_audit(with_loss, {'top': shallow}, ppm)['status'] == 'conflict'
print('Booklet recovery requires printed, covered pixels and leaves unresolved print loss flagged.')

from scan_booklet_material import BLANK_MARGIN, BLANK_SHOULDERS, confirm_material, corner_matte, material_band

outside = 32
paper = np.full((48, 360, 3), (248, 128, 128), np.uint8)
paper[:18] = (180, 140, 108)
palette = np.float32([[180*.64, 140, 108]])
coverage = np.ones(paper.shape[:2], np.bool_)
issue = {'side':'right', 'kind':'missing_paper', 'span_px':[40,320]}
pale = material_band(cv.cvtColor(paper, cv.COLOR_LAB2BGR), coverage, palette, outside, ppm)
assert confirm_material(issue, pale, ppm)['basis'] == BLANK_MARGIN

# Preserve a strip of print that is wholly outside the export. A little
# neutral paper between it and the cut must not excuse the lost artwork.
ink = paper.copy()
ink[22:28, 95:255] = (194, 109, 108)
ink[22:28, 96:255:2, 0] = 146
printed = material_band(cv.cvtColor(ink, cv.COLOR_LAB2BGR), coverage, palette, outside, ppm)
assert confirm_material(issue, printed, ppm) is None

# A printed glyph which straddles the cut must be recoverable even when
# there is too little halftone on the remainder of the side to measure.
glyph = np.full((26, 360, 3), 250, np.uint8)
glyph[2:17, 211:224] = 28
assert booklet.crossing_dark_ink(glyph, 10, ppm)
assert not booklet.crossing_dark_ink(np.full_like(glyph, 250), 10, ppm)

positions = np.arange(3,2400,2)
measured = np.full(len(positions), -.8*ppm)
measured[400:409] = np.nan
no_ink = np.zeros(len(positions), bool)
long_gap = {'side':'right', 'span_px':[3,2399]}
confidence = positions, measured, no_ink, measured, no_ink
assert confirm_material(long_gap, confidence, ppm)['basis'] == BLANK_SHOULDERS
no_ink[403] = True
assert confirm_material(long_gap, confidence, ppm) is None

page = np.full((230,260,3), 240, np.uint8)
columns = np.arange(2, page.shape[1], 2)
face = np.where(columns <= 8, 3.4, -2.)
blank = np.full(len(columns), np.nan)
printed = np.zeros(len(columns), bool)
reference = columns, blank, printed, face, printed
corner = {'side':'top', 'kind':'retained_backing', 'span_px':[2,8]}
matted = corner_matte(page, corner, reference, ppm)
assert np.array_equal(matted[:,:, :3], page)
assert matted[0,0,3] == 0 and np.all(matted[5:,:,3] == 255) and np.all(matted[:,13:,3] == 255)
printed[:3] = True
assert corner_matte(page, corner, reference, ppm) is None

from scan_booklet_raster import raster_band, raster_entries, raster_outline

# A broad darkening of scanner backing does not locate the first ink.
ppm, outside, width = 24., 62, 960
rows, cols = np.indices((88, width))
ink_start = 45 + cols / 1800
paper = np.where(rows > 33, 161, 244)
printed = 135 + 78 * ((cols + rows) % 7 < 3)
pixels = np.where(rows >= ink_start, printed, paper)
band = np.repeat(pixels[:, :, None].astype(np.uint8), 3, axis=2)
coverage = np.ones(band.shape[:2], np.bool_)
columns, edge = raster_entries(band, coverage, outside, ppm)
assert np.isfinite(edge).mean() > .98
assert np.median(edge+outside) >= 44
shadow_only = np.repeat(paper[:, :, None].astype(np.uint8), 3, axis=2)
assert not np.isfinite(raster_entries(shadow_only, coverage, outside, ppm)[1]).any()

# A natural taper has one straight cut, with subpixel alpha. Long gaps
# in the source coverage cannot produce a missing piece or a wavy edge.
outline = raster_outline(columns, edge, width, ppm)
assert outline is not None and np.max(outline) < outside-42
assert np.max(abs(np.diff(outline,n=2))) < 1e-10
blanked = edge.copy()
blanked[70:106] = np.nan
assert raster_outline(columns, blanked, width, ppm) is None
stitch = cv.cvtColor(band,cv.COLOR_BGR2BGRA)
extension = raster_band(stitch, coverage, band[outside:], outline, ppm)
assert extension is not None
assert np.array_equal(extension[-1,:,:3], band[outside-1])
stitch[outside-2,85:115,3] = 0
assert raster_band(stitch, coverage, band[outside:], outline, ppm) is None

# A long missing-ink strip can reach one corner while the other half of
# the cut is already correct. A shallow taper must not add anything in
# that sound half or cross a hole in the TIFF coverage at the affected end.
from scan_booklet_raster import taper_to_confirmed_run

knots = np.linspace(0,7200,71).astype(int)
room = np.linspace(0, .50*ppm,len(knots)-1)
repair = taper_to_confirmed_run(knots,room,7200,ppm,0)
assert repair is not None and np.max(repair[:1300]) == 0
assert np.diff(repair).max() < .008 and repair[-1] >= .28*ppm
room[:25] = np.nan
repair = taper_to_confirmed_run(knots,room,7200,ppm,0)
assert repair is not None and np.max(repair[:knots[25]]) == 0
room[-2:] = np.nan
assert taper_to_confirmed_run(knots,room,7200,ppm,0) is None

# A more generous candidate can fail the final source check. Try the
# smaller verified cut before falling back to the untouched export.
def exposed_raster(*args, backing, raster, palettes, **kwargs):
    roots=np.arange(3,export.shape[1]-3)
    offsets=np.full(len(roots),-11.)
    backing[0]=(roots,None,None,np.full(len(roots),np.nan),None)
    raster[0]=(roots,offsets)
    return {}

long = cv.cvtColor(sheet[13:18,7:367,:3],cv.COLOR_BGR2BGRA)
short = long[-3:]
fallback = np.concatenate((short[:,:,:3],export))
with patch.object(booklet,'is_large_sheet',return_value=True), \
     patch.object(booklet,'source_faces',side_effect=exposed_raster), \
     patch.object(booklet,'observations',return_value=(object(),None)), \
     patch.object(booklet,'assessment',return_value={'findings':[{'turn':0,'kind':'missing_paper'}]}), \
     patch.object(booklet,'restore_raster',return_value=iter(((long,.21,.21),(short,.13,.13)))), \
     patch.object(booklet,'recheck_raster',side_effect=(None,fallback)) as recheck:
    fixed,note=booklet.recover_booklet_edge(export,stitched,['a.tif','b.tif'],np.linalg.inv(mapping),24.*25.4)
    assert recheck.call_count==2 and note['pixels']==3 and np.array_equal(fixed,fallback)
print('Booklet raster recovery finds ink beyond shadows and keeps a straight, confirmed edge.')

from scan_booklet_material import (CONFIRMED_MIXED, CONFIRMED_RASTER, CONFIRMED_RASTER_AT_CUT,
                                   checked_tile_frame, confirm_raster)
from scan_booklet_native import (connected_native_margin, corroborated_stitched_face,
                                 render_booklet_raster_rail, render_native_extension, restore_blank_booklet_margin)
from scan_booklet_edges import scanner_paper_edge, white_scanner_paper_edge
from scan_booklet_raster import merge_booklet_raster, monotone_booklet_edge

runway = np.linspace(.20*ppm,.65*ppm,len(knots)-1)
rail = monotone_booklet_edge(knots,runway,7200,ppm,0)
assert rail is not None and np.diff(rail).min() >= -1e-11
runway[24:30] = np.nan
assert monotone_booklet_edge(knots,runway,7200,ppm,0) is None

columns=np.arange(3,1200,4)
section=dict(side='left',span_px=[3,1195],coverage=.5)
measured = np.full(len(columns),-.1*ppm)
assert confirm_raster(section,(columns,measured),None,ppm)['basis']==CONFIRMED_RASTER
measured[70:100] = -.53*ppm
assert confirm_raster(section,(columns,measured),None,ppm) is None
measured[70:100] = np.nan
pale=np.full(len(columns),np.nan)
pale[70:100] = -.55*ppm
known_paper = columns,pale,np.zeros(len(columns),bool),pale,np.zeros(len(columns),bool)
assert confirm_raster(section,(columns,measured),known_paper,ppm)['basis']==CONFIRMED_MIXED
known_paper[2][80:95] = True
assert confirm_raster(section,(columns,measured),known_paper,ppm) is None

suspect_backing = dict(kind='retained_backing',side='top',span_px=[111,127],depth_mm=.18)
empty = np.full(len(columns),np.nan)
physical = columns,empty,np.zeros(len(columns),bool),empty,np.zeros(len(columns),bool)
at_edge = (columns,np.zeros(len(columns)))
assert confirm_raster(suspect_backing,at_edge,physical,ppm)['basis']==CONFIRMED_RASTER_AT_CUT
assert confirm_raster(suspect_backing,(columns,at_edge[1]+.2*ppm),physical,ppm) is None
assert confirm_raster(dict(suspect_backing,depth_mm=.44),at_edge,physical,ppm) is None

clean = columns,np.full(len(columns),-.09*ppm),np.ones(len(columns),bool),np.zeros(len(columns),bool)
shadow = columns,np.full(len(columns),-.43*ppm),np.zeros(len(columns),bool),np.ones(len(columns),bool)
assert np.array_equal(merge_booklet_raster([clean,shadow],ppm)[1],clean[1])
unexplained = columns,np.full(len(columns),-.45*ppm),np.zeros(len(columns),bool),np.zeros(len(columns),bool)
assert np.isnan(merge_booklet_raster([clean,shadow,unexplained],ppm)[1]).all()

width = 5600
positions = np.arange(3,width-3,4)
edge = np.full(len(positions),-.42*ppm)
padded = np.zeros(width,np.int32)
exported = np.full((32,width,3),(80,105,143),np.uint8)
pixels = np.full((round(2.55*ppm),width,3),(78,102,140),np.uint8)
donor = pixels,np.zeros((width,3)),np.zeros(width),np.ones(width,bool),positions,edge,np.ones(pixels.shape[:2],bool),None
fixed,pad = render_native_extension(exported,padded,[donor],ppm)
assert pad > 2 and np.array_equal(fixed[pad:,:,:3],exported)
assert np.array_equal(fixed[1:pad,:,:3],pixels[0:pad-1])
assert (fixed[pad:,:,3]==255).all()
partially_covered = cv.cvtColor(exported,cv.COLOR_BGR2BGRA)
partially_covered[0,:,3] = 186
seamless,seam_pad = render_native_extension(partially_covered,padded,[donor],ppm)
assert np.array_equal(seamless[seam_pad:,:,:3],exported)
assert (seamless[seam_pad,:,3]==255).all()
edge[(positions>2100) & (positions<3100)] = np.nan
local = connected_native_margin(positions,edge,width,ppm)
assert local[2600]==0 and local[1200]>.25*ppm
assert np.max(abs(np.diff(local)))<.10

zero=round(2.55*ppm)
edge_row=zero-16
stock=np.full((zero+24,560,3),(225,215,203),np.uint8)
stock[:edge_row] = (161,130,148)
stock[edge_row-9:edge_row] = (76,48,61)
backing=cv.cvtColor(stock[:1,:1],cv.COLOR_BGR2LAB)[0,0].astype(np.float32)
backing[0] *= .64
coverage=np.ones(stock.shape[:2],bool)
coverage[:edge_row-19] = False
stations = np.arange(3,stock.shape[1]-3,4)
edge = scanner_paper_edge(stock,coverage,backing[None],stations,zero,ppm)
assert np.isfinite(edge).mean()>.95 and abs(np.nanmedian(edge)+16)<=2
coverage[:edge_row+2]=False
assert np.isnan(scanner_paper_edge(stock,coverage,backing[None],stations,zero,ppm)).all()

# Dark ink can meet coloured backing through a soft highlight or shadow.
# Its hue must remain on the paper side through the current cut.
from scan_booklet_edges import dark_booklet_face
matte = np.array([170.,137.,109.],np.float32)
ink = np.array([77.,131.,124.],np.float32)
positions = np.arange(zero+24)-zero
mix = np.clip((positions+26.)/13.,0.,1.)
profile = ((1-mix[:,None,None])*matte+mix[:,None,None]*ink)
profile = np.broadcast_to(profile,(len(positions),len(stations),3)).copy()
valid = np.ones(profile.shape[:2],bool)
anchors = np.ones(len(stations),bool)
backdrop = np.broadcast_to(matte,(len(stations),3))
soft = dark_booklet_face(profile,valid,anchors,backdrop,zero,ppm)
assert np.isfinite(soft).all() and -20. <= np.median(soft) <= -13.
shadowed = profile.copy()
shadowed[zero-13:zero-3,:,0] = 15.
assert np.isnan(dark_booklet_face(shadowed,valid,anchors,backdrop,zero,ppm)).all()
assert np.isnan(dark_booklet_face(profile,valid,~anchors,backdrop,zero,ppm)).all()

# A straight printed strip uses both independent readings and preserves
# every already exported pixel. One disputed portion vetoes the extension.
from scan_vinyl_booklet import backed_booklet_strip
page = np.full((100,560,3),67,np.uint8)
straight = np.full(len(stations),-.76*ppm)
with patch('scan_vinyl_booklet.printed_extension',
           side_effect=lambda atlas,view,frame,extent,ppm,backed: np.full((extent,560,3),69,np.uint8)):
    candidate, pad = backed_booklet_strip(page,np.eye(3),None,(stations,straight),(stations,straight),ppm)
    assert .55*ppm<=pad<=.65*ppm and np.array_equal(candidate[pad:,:,:3],page)
    competing = straight.copy()
    competing[50:86] += .56*ppm
    assert backed_booklet_strip(page,np.eye(3),None,(stations,straight),(stations,competing),ppm) is None

neutral_lid = np.array([[160.,128.,128.]],np.float32)
neutral_print = np.full((zero+24,560,3),(108,140,183),np.uint8)
neutral_print[:zero-10] = 248
white_edge = white_scanner_paper_edge(neutral_print,np.ones(neutral_print.shape[:2],bool),
                                      neutral_lid,stations,zero,ppm)
assert np.isfinite(white_edge).mean()>.95 and abs(np.nanmedian(white_edge)+10)<=2
cast = np.full_like(neutral_print,248)
cast[:] = (248 - 88*np.exp(-((np.arange(len(cast))-zero+12)/6.)**2)).astype(np.uint8)[:,None,None]
assert np.isnan(white_scanner_paper_edge(cast,np.ones(cast.shape[:2],bool),neutral_lid,stations,zero,ppm)).all()

photo = np.full((zero,1000,3),(184,201,213),np.uint8)
photo[:zero-14] = (161,130,148)
stations = np.arange(3,photo.shape[1]-3,4)
present = np.ones(photo.shape[:2],bool)
face = np.full(len(stations),-14.)
upper = present.copy()
upper[:,575:] = False
lower = present.copy()
lower[:,:425] = False
shifted_edge = np.roll(photo,7,axis=0)
shifted_edge[:7] = photo[0]
def scanned_strip(pixels,mask,edge):
    return pixels,None,None,None,stations,None,mask,edge
assert np.array_equal(corroborated_stitched_face(photo,present,[
    scanned_strip(photo,upper,face),scanned_strip(photo,lower,face),
    scanned_strip(shifted_edge,present,face+7),
],zero,ppm),face)
assert corroborated_stitched_face(photo,present,[
    scanned_strip(shifted_edge,present,face+7),
],zero,ppm) is None
uncovered = present.copy()
uncovered[zero-14,250:700] = False
assert corroborated_stitched_face(photo,uncovered,[scanned_strip(photo,present,face)],zero,ppm) is None

pale = np.full((zero+32,1000,3),245,np.uint8)
pale[:zero-25] = (161,130,148)
sheet = pale[zero:].copy()
covered = np.ones(pale.shape[:2],bool)
cut = np.zeros(sheet.shape[1],np.int32)
stations = np.arange(3,len(cut)-3,4)
paper = np.full(len(stations),-25.)
recovery = restore_blank_booklet_margin(sheet,cut,pale,covered,stations,paper,zero,ppm)
assert recovery is not None
more_paper,pad = recovery
assert pad>5 and np.array_equal(more_paper[pad:,:,:3],sheet)
assert np.all(more_paper[1:pad,:,:3]==245)
covered[zero-3,350:650]=False
assert restore_blank_booklet_margin(sheet,cut,pale,covered,stations,paper,zero,ppm) is None
in_shade = pale.copy()
in_shade[zero-25:] = 220
shade_mask = np.ones(in_shade.shape[:2],bool)
assert restore_blank_booklet_margin(in_shade[zero:].copy(),cut,in_shade,shade_mask,stations,paper,zero,ppm) is not None
shade_mask[zero-3,350:650]=False
assert restore_blank_booklet_margin(in_shade[zero:].copy(),cut,in_shade,shade_mask,stations,paper,zero,ppm) is None

raw_print = np.full((zero+32,1000,3),(130,155,185),np.uint8)
raw_print[:zero-25] = (161,130,148)
sheet = raw_print[zero:].copy()
coverage = np.ones(raw_print.shape[:2],bool)
proved = stations,np.full(len(stations),-20.)
rail = render_booklet_raster_rail(sheet,cut,(raw_print,coverage),proved,None,zero,ppm)
assert rail is not None and np.array_equal(rail[0][rail[1]:,:,:3],sheet)
coverage[zero-3,350:650]=False
assert render_booklet_raster_rail(sheet,cut,(raw_print,coverage),proved,None,zero,ppm) is None

from scan_vinyl_booklet import follows_booklet_shape, measured_booklet_gain
straight = np.zeros(4200,np.int32)
added = np.rint(9*np.sin(np.linspace(0,np.pi,len(straight)))**2).astype(np.int32)
assert follows_booklet_shape(straight,straight,5,None,ppm)
assert not follows_booklet_shape(straight,9-added,9,None,ppm)
tiny_wave = np.rint(4*np.sin(np.linspace(0,np.pi,len(straight)))**2).astype(np.int32)
assert not follows_booklet_shape(straight,4-tiny_wave,4,None,ppm)
angled = np.rint(np.linspace(0,4,len(straight))).astype(np.int32)
assert follows_booklet_shape(straight,angled,4,None,ppm)
sample = np.arange(3,len(straight)-3,4)
old_face = sample,np.full(len(sample),-12.)
new_face = sample,np.full(len(sample),-4.)
assert measured_booklet_gain(old_face,new_face,straight,straight,8,ppm)
assert not measured_booklet_gain(old_face,(sample,np.full(len(sample),6.)),straight,straight,8,ppm)

from scan_booklet_material import confirm_clear_booklet_edge, confirm_small_booklet_corner, confirm_small_booklet_trim
from scan_booklet_edges import (booklet_edge_exposure, booklet_upper_leaf_edge, merge_booklet_paper_faces,
                                pale_booklet_face_after_shadow, unprinted_booklet_shadow,
                                white_backing_at_booklet_cut)

overlap_ppm = 24.
overlap_width, overlap_zero = 96, 60
overlap_columns = np.arange(3, overlap_width-3, 4)
depths = np.full(len(overlap_columns), -7.)
edge_lab = np.zeros((90,overlap_width,3), np.uint8)
edge_lab[:overlap_zero-7] = [190,138,113]
edge_lab[overlap_zero-7:] = [130,128,129]
edge_coverage = np.ones(edge_lab.shape[:2], bool)
edge_coverage[:overlap_zero-24] = False
lit_scan = cv.cvtColor(edge_lab,cv.COLOR_LAB2BGR)
shade_lab = edge_lab.copy()
shade_lab[overlap_zero-24:overlap_zero-7, :, 0] = 77
shaded_scan = cv.cvtColor(shade_lab,cv.COLOR_LAB2BGR)
far_depths = depths - 7.
lit_state = booklet_edge_exposure(lit_scan,edge_coverage,overlap_columns,depths,overlap_zero,overlap_ppm)
shadow_state = booklet_edge_exposure(shaded_scan,np.ones_like(edge_coverage),overlap_columns,far_depths,overlap_zero,overlap_ppm)
assert lit_state[0].all() and not lit_state[1].any()
assert shadow_state[1].all() and not shadow_state[0].any()
merged, overlap = merge_booklet_paper_faces([depths,far_depths],[lit_state,shadow_state],overlap_ppm)
assert np.array_equal(overlap,depths) and np.array_equal(merged,depths)
unclassified = (np.zeros_like(lit_state[0]), np.zeros_like(lit_state[1]))
merged, overlap = merge_booklet_paper_faces([depths,far_depths-3],[lit_state,unclassified],overlap_ppm)
assert np.isnan(merged).all() and np.isnan(overlap).all()
_, overlap = merge_booklet_paper_faces([depths,far_depths-13],[lit_state,shadow_state],overlap_ppm)
assert np.isnan(overlap).all()

white_lab = edge_lab.copy()
white_lab[:overlap_zero-7] = [242,129,128]
white_scan = cv.cvtColor(white_lab,cv.COLOR_LAB2BGR)
verified_white = np.ones(len(overlap_columns),bool)
without_white_proof = booklet_edge_exposure(white_scan,edge_coverage,overlap_columns,depths,overlap_zero,overlap_ppm)
assert not without_white_proof[0].any()
white_lit = booklet_edge_exposure(white_scan,edge_coverage,overlap_columns,depths,overlap_zero,overlap_ppm,
                                  white_face=verified_white)
assert white_lit[0].all() and not white_lit[1].any()
white_lab[overlap_zero-24:overlap_zero-7,:,0] = 179
dimmed_white = cv.cvtColor(white_lab,cv.COLOR_LAB2BGR)
white_shadow = booklet_edge_exposure(dimmed_white,np.ones_like(edge_coverage),overlap_columns,
                                     far_depths,overlap_zero,overlap_ppm,white_face=verified_white)
assert white_shadow[1].all() and not white_shadow[0].any()
_, overlap = merge_booklet_paper_faces([depths,far_depths],[white_lit,white_shadow],overlap_ppm)
assert np.array_equal(overlap,depths)

assert white_backing_at_booklet_cut(white_scan,np.ones_like(edge_coverage),overlap_columns,
                                   overlap_zero,overlap_ppm).all()
assert not white_backing_at_booklet_cut(dimmed_white,np.ones_like(edge_coverage),overlap_columns,
                                       overlap_zero,overlap_ppm).any()
blank_lab = np.empty_like(edge_lab)
blank_lab[:24] = [190,138,113]
blank_lab[24:] = [247,129,128]
blank_lab[24:68,:,0] = np.rint(247.-131.*np.exp(-np.arange(44)/18.))[:,None]
blank_source = cv.cvtColor(blank_lab,cv.COLOR_LAB2BGR)
shade_face = np.full(len(overlap_columns),24-overlap_zero)
assert np.isfinite(unprinted_booklet_shadow(blank_source,np.ones_like(edge_coverage),overlap_columns,
                                           shade_face,overlap_zero,overlap_ppm)).all()
blank_lab[41:51,26:67] = [43,129,128]
printed_source = cv.cvtColor(blank_lab,cv.COLOR_LAB2BGR)
painted = (overlap_columns>=31)&(overlap_columns<=62)
result = unprinted_booklet_shadow(printed_source,np.ones_like(edge_coverage),overlap_columns,
                                  shade_face,overlap_zero,overlap_ppm)
assert not np.isfinite(result[painted]).any()

# In a deep cast shadow the coloured backing can lie outside the narrow
# band. Require that wider source observation before confirming blank stock.
wide_zero = 98
depth = np.arange(124)-wide_zero
measurements = [-98,-65,-55,-48,-32,-26,-20,-14,-8,0,25]
lab_levels = [
    [188,188,140,68,64,142,189,228,245,249,249],
    [139,139,139,138,137,135,130,129,129,129,129],
    [112,112,112,113,114,118,123,126,128,128,128],
]
levels = np.rint([np.interp(depth,measurements,level) for level in lab_levels]).T.astype(np.uint8)
wide_lab = np.repeat(levels[:,None],overlap_width,axis=1)
wide_scan = cv.cvtColor(wide_lab,cv.COLOR_LAB2BGR)
wide_coverage = np.ones(wide_scan.shape[:2],bool)
narrow = slice(wide_zero-overlap_zero,None)
narrow_face = pale_booklet_face_after_shadow(wide_scan[narrow],wide_coverage[narrow],overlap_columns,
                                            overlap_zero,overlap_ppm)
assert np.isnan(narrow_face).all()
wide_face = pale_booklet_face_after_shadow(wide_scan,wide_coverage,overlap_columns,wide_zero,overlap_ppm)
wide_margin = unprinted_booklet_shadow(wide_scan,wide_coverage,overlap_columns,wide_face,wide_zero,overlap_ppm)
assert np.isfinite(wide_margin).all() and -12. <= np.median(wide_margin) <= -8.

stack = np.empty_like(edge_lab)
stack[:34] = [244,128,128]
stack[34:] = [51,130,128]
stack[61:64] = [151,129,129]
stack[64:] = [78,132,127]
outside_stack = np.full(len(overlap_columns),34-overlap_zero)
stacked_scan = cv.cvtColor(stack,cv.COLOR_LAB2BGR)
ridge = booklet_upper_leaf_edge(stacked_scan,np.ones_like(edge_coverage),overlap_columns,
                                 outside_stack,overlap_zero,overlap_ppm)
assert np.isfinite(ridge).all() and abs(np.median(ridge)-2.)<=1.
unproved_outside = np.full(len(overlap_columns),61-overlap_zero)
assert not np.isfinite(booklet_upper_leaf_edge(stacked_scan,np.ones_like(edge_coverage),overlap_columns,
                                              unproved_outside,overlap_zero,overlap_ppm)).any()

from scan_booklet_edges import booklet_leaf_after_dark_gap, paper_corner_fibres
from scan_booklet_raster import printed_dot_boundary

# Press dots are still present where a diffuse shadow obscures the stock edge.
pattern_width = 352
pattern = np.zeros((90,pattern_width,3),np.uint8)
pattern[:overlap_zero-21] = [244,128,128]
pattern[overlap_zero-21:] = [203,128,129]
for row in range(overlap_zero-21,overlap_zero-4):
    pattern[row,:,0] = round(228-85*np.exp(-(row-(overlap_zero-21))/8.))
dot_x = np.arange(pattern_width)
for row in range(overlap_zero-4,len(pattern)):
    pattern[row,:,0] = np.rint(191+21.*np.sin(dot_x*2*np.pi/5.+row*.6))
    pattern[row,:,1] = np.rint(130+12.*np.cos(dot_x*2*np.pi/5.+row*.6))
sheet_coverage = np.ones(pattern.shape[:2],bool)
dot_columns = np.arange(3,pattern_width-3,4)
dot_scan = cv.cvtColor(pattern,cv.COLOR_LAB2BGR)
dot_edges = printed_dot_boundary(dot_scan,sheet_coverage,dot_columns,overlap_zero,overlap_ppm)
assert np.isfinite(dot_edges[7:-7]).all() and np.max(np.abs(dot_edges[7:-7]+4.))<=3.
blank = pattern.copy()
blank[overlap_zero-4:] = [191,130,129]
assert not np.isfinite(printed_dot_boundary(cv.cvtColor(blank,cv.COLOR_LAB2BGR),sheet_coverage,
                                            dot_columns,overlap_zero,overlap_ppm)).any()
missing = sheet_coverage.copy()
missing[:,90:180] = False
in_gap = (dot_columns>=90) & (dot_columns<180)
assert np.isnan(printed_dot_boundary(dot_scan,missing,dot_columns,overlap_zero,overlap_ppm)[in_gap]).all()

# A lit but worn tip has fibre texture and darker print underneath. A
# smooth gray patch in a white scanner shadow does not establish a corner.
corner_lab = np.full((90,124,3),[243,129,128],np.uint8)
corner_lab[overlap_zero+8:] = [88,130,128]
random = np.random.default_rng(42)
corner_lab[overlap_zero:overlap_zero+9,:30,0] = 220+random.integers(-17,18,(9,30))
corner_columns = np.arange(corner_lab.shape[1])
corner_coverage = np.ones(corner_lab.shape[:2],bool)
corner_scan = cv.cvtColor(corner_lab,cv.COLOR_LAB2BGR)
fibre = paper_corner_fibres(corner_scan,corner_coverage,corner_columns,overlap_zero,overlap_ppm)
assert fibre[8:24].all()
corner_lab[overlap_zero:overlap_zero+9,:30,0] = 220
assert not paper_corner_fibres(cv.cvtColor(corner_lab,cv.COLOR_LAB2BGR),corner_coverage,
                               corner_columns,overlap_zero,overlap_ppm).any()

# The lower leaf and the tinted backdrop cannot be mistaken for the
# foreground sheet when both layers and the intervening gap are visible.
stacked = np.full((90,pattern_width,3),[185,139,112],np.uint8)
stacked[overlap_zero-28:overlap_zero-15] = [204,133,145]
stacked[overlap_zero-15:overlap_zero-7] = [94,134,131]
for row in range(overlap_zero-7,len(stacked)):
    stacked[row,:,0] = np.rint(211+18*np.sin(dot_x*2*np.pi/5.+row*.6))
    stacked[row,:,1] = np.rint(125+10*np.cos(dot_x*2*np.pi/5.+row*.6))
    stacked[row,:,2] = 149
measured_stack = np.full(len(dot_columns),-28)
raised = booklet_leaf_after_dark_gap(cv.cvtColor(stacked,cv.COLOR_LAB2BGR),sheet_coverage,
                                     dot_columns,measured_stack,overlap_zero,overlap_ppm)
assert np.isfinite(raised[7:-7]).all() and abs(np.median(raised[7:-7])+7.)<=3.
stacked[overlap_zero-28:overlap_zero-15] = [93,134,131]
assert not np.isfinite(booklet_leaf_after_dark_gap(cv.cvtColor(stacked,cv.COLOR_LAB2BGR),sheet_coverage,
                                                   dot_columns,measured_stack,overlap_zero,overlap_ppm)).any()

from scan_booklet_native import (limit_white_booklet_extension, refine_registered_booklet_line,
                                 render_registered_booklet_line, straight_booklet_trim)
from scan_vinyl_booklet import carry_unchanged_booklet_sides, remove_registered_corner_backing

# A straight, measured margin restores real scan pixels and keeps a small
# existing corner transparent. Missing coverage cannot be extrapolated.
rail_ppm = 600 / 25.4
band_zero = 60
page = np.full((90,260,4),255,np.uint8)
page[:,:,:3] = (122,169,211)
page[:, -2:, 3] = 0
band = np.empty((85,260,3),np.uint8)
band[:band_zero-9] = (204,152,174)
band[band_zero-9:] = (122,169,211)
coverage = np.ones(band.shape[:2],bool)
rail_cols = np.arange(3,257,4)
rail_edge = rail_cols,np.full(len(rail_cols),-9.)
crop = np.zeros(260,int)
strip,pad = render_registered_booklet_line(page,crop,(band,coverage),rail_edge,band_zero,rail_ppm)
assert pad > 0 and np.array_equal(strip[pad:],page)
assert np.array_equal(strip[:pad,:-2,:3],band[band_zero-pad:band_zero,:-2])
assert not strip[:pad,-2:,3].any()
coverage[band_zero-2,100] = False
assert render_registered_booklet_line(page,crop,(band,coverage),rail_edge,band_zero,rail_ppm) is None

# Continue an earlier recovery on the same side without stretching the
# existing print or retaining a coloured speck at an adjoining corner.
slope_cut = np.rint(np.linspace(7,1,page.shape[1])).astype(int)
sloped = page.copy()
sloped[:,:,3] = np.where(np.arange(len(page))[:,None]>=slope_cut,255,0)
sloped_band = np.full((85,260,3),(122,169,211),dtype=np.uint8)
sloped_band[band_zero-9:band_zero,0:4] = (192,154,181)
stock_hue = cv.cvtColor(sloped_band[band_zero-2:band_zero,0:1],cv.COLOR_BGR2LAB)[0,0].astype(float)
calibrated = np.array([stock_hue])
extension = (rail_cols,np.full(len(rail_cols),-9.))
full_coverage = np.ones(sloped_band.shape[:2],bool)
result,pad = refine_registered_booklet_line(sloped,slope_cut,(sloped_band,full_coverage),extension,
                                            calibrated,band_zero,rail_ppm)
prior = sloped[:,:,3]==255
assert np.array_equal(result[pad:][prior],sloped[prior])
assert np.count_nonzero(result[:,:,3])>np.count_nonzero(sloped[:,:,3])
assert not result[:pad+slope_cut[0],0,3].any()

# A matching scanner-colour speck can be removed from an opaque crop.
# An isolated printed mark of the same colour must keep its opacity.
corner_sheet = np.full((90,260,3),220,np.uint8)
corner_sheet[:4,:6] = (190,125,155)
corner_sheet[10:14,12:16] = corner_sheet[0,0]
corner_tint = cv.cvtColor(corner_sheet[:1,:1],cv.COLOR_BGR2LAB).reshape(1,3)
corner_issue = [{'side':'top','span_px':[3,6]}]
cleaned = remove_registered_corner_backing(corner_sheet,corner_issue,corner_tint,
                                           (corner_sheet,np.eye(3)),rail_ppm)
assert cleaned is not None and np.array_equal(cleaned[:,:,:3],corner_sheet)
assert np.count_nonzero(cleaned[:,:,3]==0)==24 and (cleaned[10:14,12:16,3]==255).all()
different_source = corner_sheet.copy()
different_source[:4,:6] = 220
assert remove_registered_corner_backing(corner_sheet,corner_issue,corner_tint,
                                        (different_source,np.eye(3)),rail_ppm) is None
mixed = corner_tint.astype(int)+[2,0,7]
light_fibre = corner_tint.astype(int)+[35,0,7]
corner_sheet[4,:6] = cv.cvtColor(mixed.reshape(1,1,3).astype(np.uint8),cv.COLOR_LAB2BGR)[0,0]
corner_sheet[5,:6] = cv.cvtColor(light_fibre.reshape(1,1,3).astype(np.uint8),cv.COLOR_LAB2BGR)[0,0]
cleaned = remove_registered_corner_backing(corner_sheet,corner_issue,corner_tint,
                                           (corner_sheet,np.eye(3)),rail_ppm,include_fringe=True)
assert cleaned is not None and (cleaned[4,:6,3]==0).all() and (cleaned[5,:6,3]==255).all()
straight_sheet = np.full((300,1000,4),125,np.uint8)
straight_sheet[:,:,3] = 255
rail_columns = np.arange(3,997,4)
edge = np.linspace(5,1,len(rail_columns))
trimmed = straight_booklet_trim(straight_sheet,(rail_columns,edge),overlap_ppm)
assert trimmed is not None and np.array_equal(trimmed[:,:,:3],straight_sheet[:,:,:3])
assert (trimmed[:,:,3]<128).any() and np.array_equal(trimmed[12:],straight_sheet[12:])
contrary = edge.copy()
contrary[99:122] -= 18.
assert straight_booklet_trim(straight_sheet,(rail_columns,contrary),overlap_ppm) is None

# A straight white margin should only recover the light, measured paper.
white_sheet = np.full((100,240,4),250,np.uint8)
white_sheet[:,:,3] = 255
wide_margin = np.concatenate((white_sheet[:15].copy(),white_sheet))
wide_margin[:9,35:210,:3] = 164
zero_cut = np.zeros(white_sheet.shape[1],int)
light_margin, light_pad = limit_white_booklet_extension(white_sheet,zero_cut,wide_margin,15,overlap_ppm)
assert light_pad == 6 and np.array_equal(light_margin[light_pad:],white_sheet)
assert np.array_equal(light_margin[:light_pad],wide_margin[9:15])
printed_sheet = white_sheet.copy()
printed_sheet[:15,:,:3] = [41,68,124]
assert limit_white_booklet_extension(printed_sheet,zero_cut,wide_margin,15,overlap_ppm)[1] == 15
wide_margin[:14,35:210,:3] = 164
assert limit_white_booklet_extension(white_sheet,zero_cut,wide_margin,15,overlap_ppm) is None

# A comparison can change its reading of a neighboring page after the
# stitch is extended. Only carry prior checks when those pixels are exact,
# and preserve any uncertainty that was already present.
old_booklet = np.full((120,180,3),126,np.uint8)
expanded_booklet = np.full((124,180,4),255,np.uint8)
expanded_booklet[:,:,:3] = 126
prior_booklet = {
    'findings':[],
    'unmeasured':[{'side':'left','span_px':[21,80]},{'side':'bottom','span_px':[3,120]}],
    'side_lengths':{'top':180,'right':120,'bottom':180,'left':120},
}
new_booklet = {
    'findings':[{'side':'right','kind':'missing_paper','span_px':[14,30]}],
    'unmeasured':[],
    'side_lengths':{'top':180,'right':124,'bottom':180,'left':124},
}
carried = carry_unchanged_booklet_sides(prior_booklet,new_booklet,old_booklet,expanded_booklet,
                                        'bottom',2,4,overlap_ppm)
assert carried is not None and carried['status']=='unmeasured'
assert carried['unmeasured']==[{'side':'left','span_px':[25,84]}]
corner_finding = dict(new_booklet,findings=[{'side':'right','kind':'retained_backing','span_px':[116,123]}])
assert carry_unchanged_booklet_sides(prior_booklet,corner_finding,old_booklet,expanded_booklet,
                                      'bottom',2,4,overlap_ppm) is None
expanded_booklet[44,12,0] = 223
assert carry_unchanged_booklet_sides(prior_booklet,new_booklet,old_booklet,expanded_booklet,
                                      'bottom',2,4,overlap_ppm) is None

from scan_paper_border import backing_palette, measure_oriented_side, measure_side
from scan_paper_border_review import merge_edge_readings
pad = round(2.6*overlap_ppm)
paper_image = np.full((312,416,3),236,np.uint8)
paper_image[70:246,64:350] = [70,109,153]
paper_mask = np.zeros((312-2*pad,416-2*pad), bool)
paper_mask[70-pad:246-pad,64-pad:350-pad] = True
full_coverage = np.ones(paper_image.shape[:2],bool)
palette = backing_palette(paper_image)
for turn in range(4):
    observed = measure_side(paper_image,full_coverage,paper_mask,turn,pad,overlap_ppm,palette)
    view = np.rot90(paper_mask,turn)
    cuts = view.argmax(axis=0)
    start, stop = int(cuts.min()), int(cuts.max())+2*pad
    narrow = measure_oriented_side(np.rot90(paper_image,turn)[start:stop],
                                   np.rot90(full_coverage,turn)[start:stop],cuts,view.any(axis=0),
                                   pad-start,pad,overlap_ppm,palette)
    assert np.array_equal(narrow.valid,observed.valid) and np.array_equal(narrow.offsets,observed.offsets)
    assert np.array_equal(merge_edge_readings([[observed],[narrow]],overlap_ppm)[0].valid,narrow.valid)
interval = dict(side='right',kind='missing_paper',span_px=[140,840],depth_mm=1.3)
near_trim = sample,np.full(len(sample),-.42*ppm)
large_trim = sample,np.full(len(sample),-1.10*ppm)
assert confirm_small_booklet_trim(interval,near_trim,near_trim,ppm) is not None
assert confirm_small_booklet_trim(interval,large_trim,near_trim,ppm) is None
assert confirm_small_booklet_trim(dict(interval,kind='retained_backing'),near_trim,near_trim,ppm) is None
assert confirm_clear_booklet_edge(interval,(sample,near_trim[1],None),near_trim,None,ppm) is not None
assert confirm_clear_booklet_edge(interval,(sample,large_trim[1],None),large_trim,None,ppm) is None
flat_span = dict(interval,span_px=[420,740],kind=None)
between = (sample>=418) & (sample<=742)
empty = np.full(len(sample),np.nan)
shoulders = sample,np.where(between,np.nan,-.26*ppm)
quiet_collar = sample,empty,None,between,empty
assert confirm_clear_booklet_edge(flat_span,quiet_collar,shoulders,shoulders,ppm) is not None
assert confirm_clear_booklet_edge(flat_span,quiet_collar,large_trim,shoulders,ppm) is None
fold_shading = sample,empty,None,np.zeros(len(sample),bool),np.where(between,.22*ppm,np.nan)
assert confirm_clear_booklet_edge(flat_span,fold_shading,(sample,empty),None,ppm) is not None
assert confirm_clear_booklet_edge(flat_span,fold_shading,large_trim,None,ppm) is None
edge_tip = dict(side='right',span_px=[4140,4197])
tip_audit = dict(side_lengths={'right':4200},findings=[],unmeasured=[edge_tip])
assert confirm_small_booklet_corner(edge_tip,(sample,np.full(len(sample),2.)),tip_audit,ppm) is not None
assert confirm_small_booklet_corner(edge_tip,(sample,np.full(len(sample),8.)),tip_audit,ppm) is None
assert confirm_small_booklet_corner(edge_tip,(sample,empty),tip_audit,ppm) is None

# The upper leaf remains distinct when the last sample of a short ridge is
# hidden. An interior hole in the trace or an observed jump needs review.
from scan_booklet_material import confirmed_upper_leaf_interval
from scan_vinyl_booklet import matching_booklet_corner_backing
stations = np.arange(60,112,4)
raised = np.full(len(stations),-3.)
raised[-1] = np.nan
assert confirmed_upper_leaf_interval(stations,raised,60,108,24.) is not None
with_gap = raised.copy()
with_gap[6] = np.nan
assert confirmed_upper_leaf_interval(stations,with_gap,60,108,24.) is None
with_jog = raised.copy()
with_jog[-1] = -21.
assert confirmed_upper_leaf_interval(stations,with_jog,60,108,24.) is None

local = np.full((27,80,3),(195,165,175),np.uint8)
local[18:] = (86,121,156)
local[18:21,5:14] = local[0,0]
corner = cv.cvtColor(local[18:],cv.COLOR_BGR2BGRA)
corner[:,:,:3] += 10  # Modest exposure adjustment during assembly.
removed = matching_booklet_corner_backing(local,corner,18,24.)
assert removed is not None and np.count_nonzero(removed)==27
local[18:,5:14] = local[0,0]   # A strip continuing past the probe is not a speck.
corner = cv.cvtColor(local[18:],cv.COLOR_BGR2BGRA)
assert matching_booklet_corner_backing(local,corner,18,24.) is None

# Restore a shadow only when the lit TIFF shows the same original print.
# Independently registered interior pixels and already lit areas stay exact.
from scan_booklet_shadow import replace_shadowed_booklet_strip
shadow_ppm = 24.
outside = 89
width = 1100
generator = np.random.default_rng(42)
paper = cv.GaussianBlur(generator.integers(118,240,(63,width,3),dtype=np.uint8),(3,3),.52)
bright = np.full((outside+len(paper),width,3),(182,154,177),np.uint8)
bright[outside-15:outside] = paper[0]
bright[outside:] = paper
shaded = bright.copy()
loss = np.linspace(103.,0.,16).round().astype(np.uint8)
shaded[outside:outside+len(loss),:720] -= loss[:,None,None]
shadowed_output = shaded[outside:].copy()
stations = np.arange(3,width-3,4)
visible = np.ones(bright.shape[:2],bool)
depths = np.full(len(stations),-15.)
lit = np.ones(len(stations),bool)
shadow = stations<720
dark_read = (shaded,visible,depths,~shadow,shadow)
lit_read = (np.roll(bright,2,axis=1),visible,depths,lit,~lit)
clean = replace_shadowed_booklet_strip(shadowed_output,dark_read,lit_read,outside,stations,shadow_ppm)
assert clean is not None
assert np.array_equal(clean[:3,400:460],paper[:3,400:460])
assert np.array_equal(clean[22:],shadowed_output[22:len(clean)])
assert np.array_equal(clean[:,800:],shadowed_output[:len(clean),800:])
wrong = (bright[:,::-1].copy(),visible,depths,lit,~lit)
assert replace_shadowed_booklet_strip(shadowed_output,dark_read,wrong,outside,stations,shadow_ppm) is None
unclear = (bright,visible,depths,~lit,shadow)
assert replace_shadowed_booklet_strip(shadowed_output,dark_read,unclear,outside,stations,shadow_ppm) is None

# The white-lid route uses two registered TIFFs and a safe straight line
# inside the press raster. A gap on that line must stay unmeasured.
from scan_booklet_native import white_booklet_overlap, white_booklet_rail
stations = np.arange(3,2398,4)
trace = np.linspace(-26.,-17.,len(stations))
white = np.full((62,2400,3),246,np.uint8)
valid = np.ones(white.shape[:2],bool)
donor = (white,None,None,None,stations,trace,valid,None)
shifted = (*donor[:5],trace+2.,*donor[6:])
assert white_booklet_overlap([donor,shifted],stations,24.)
assert not white_booklet_overlap([donor],stations,24.)
purple = np.full_like(white,(195,144,167))
assert not white_booklet_overlap([donor,(purple,*shifted[1:])],stations,24.)
rail = white_booklet_rail(stations,trace,2400,24.)
assert rail is not None and np.ptp(np.diff(rail))<1e-10
assert np.all(rail[stations]>trace)
broken = trace.copy()
broken[290:308] = np.nan
assert white_booklet_rail(stations,broken,2400,24.) is None

# Preserve the unmeasured part of a coloured-lid edge. Recover only the
# straight extension traced within the lit TIFF up to the corner.
from scan_booklet_native import lit_booklet_tail_rail
stations = np.arange(3,1197,4)
lit = stations>=440
face = np.where(lit,np.linspace(-12.,-4.,len(stations)),np.nan)
extent = lit_booklet_tail_rail(stations,face,lit,1200,24.)
assert extent is not None and np.array_equal(extent[:440],np.zeros(440))
assert 3.<extent[-1]<4. and np.all(extent[stations[lit]] < -face[lit])
missing = lit.copy()
missing[170:185] = False
assert lit_booklet_tail_rail(stations,face,missing,1200,24.) is None
missing = lit & (stations<1160)
assert lit_booklet_tail_rail(stations,face,missing,1200,24.) is None

raw_tile=np.random.default_rng(128).integers(50,230,(940,1000),dtype=np.uint8)
assembled=np.zeros((1000,1090),np.uint8)
assembled[27:967,34:1034]=raw_tile
mask=assembled>0
tile_placement=np.float64([[1,0,34],[0,1,27],[0,0,1]])
assert np.array_equal(checked_tile_frame(raw_tile,assembled,mask,tile_placement),tile_placement)
tile_placement[0,2] += 15
assert checked_tile_frame(raw_tile,assembled,mask,tile_placement) is None

with patch.object(booklet,'is_large_sheet',return_value=True), \
     patch.object(booklet,'measure_booklet',return_value={}), \
     patch.object(booklet.cv,'imread',return_value=np.zeros((600,620,3),np.uint8)):
    unsettled=booklet.verify_booklet_gaps('booklet.png',['a.tif','b.tif'],600,
        {'status':'unmeasured','reason':'too few matching print points in the source'},
        source_frames={'a.tif':tile_placement.tolist()})
assert unsettled['status']=='unmeasured' and len(unsettled['unmeasured'])==4
assert unsettled['side_lengths']=={'top':620,'right':600,'bottom':620,'left':600}

# The verifier can re-check a distant, independently measured flank after
# changing a corner. An unconfirmed near-corner span still vetoes it.
plain=np.full((360,360,3),245,np.uint8)
matte=cv.cvtColor(plain,cv.COLOR_BGR2BGRA)
flank=dict(side='top',span_px=[40,260],coverage=0.)
corner=dict(side='top',turn=0,kind='retained_backing',span_px=[3,9])
corner_audit=dict(status='conflict',findings=[corner],unmeasured=[flank],side_lengths={'top':360})

def confirm_flank(*args,face_evidence,**kwargs):
    face_evidence['top']=shallow

with patch.object(booklet,'is_large_sheet',return_value=True), \
     patch.object(booklet.cv,'imread',return_value=plain), \
     patch.object(booklet,'recover_jacket_overlaps',side_effect=confirm_flank), \
     patch.object(booklet,'measure_booklet',return_value={'top':reference}), \
     patch.object(booklet,'corner_matte',return_value=matte), \
     patch.object(booklet,'observations',return_value=(object(),None)), \
     patch.object(booklet,'assessment',return_value={'findings':[],'unmeasured':[flank],'side_lengths':{'top':360}}) as check, \
     patch.object(booklet,'save') as commit:
    final=booklet.verify_booklet_gaps('frame.png',['a.tif','b.tif'],12.*25.4,corner_audit)
    assert final['status']=='verified' and commit.call_count==1
    check.return_value['unmeasured']=[dict(flank,span_px=[3,22])]
    final=booklet.verify_booklet_gaps('frame.png',['a.tif','b.tif'],12.*25.4,corner_audit)
    assert final['status']=='conflict' and commit.call_count==1
print('Booklet checks require measured raster, blank paper or independently matched tile geometry.')

# A booklet can show a second dark leaf and white paper fibres. Require an
# actual edge signal and reject a proposed cut crossing lettering or colour.
import scan_booklet_leaf as leaf
plain_leaf = np.full((100, 2200, 3), 65, np.uint8)
assert leaf.leaf_inset(plain_leaf, 20.) is None
for level in (16, 113):
    layered = plain_leaf.copy()
    layered[:6, :900] = level
    ends = leaf.leaf_inset(layered, 20.)
    assert ends is not None and 6 <= ends[0] <= 16 and ends[1] <= ends[0]
    layered[:8, 1200:1240] = [255, 0, 0]
    assert leaf.leaf_inset(layered, 20.) is None
registered = {'tile': np.eye(3)}
inset = {'tile': np.float64([[1,0,-12],[0,1,0],[0,0,1]])}
page = np.full((500,500,3), 60, np.uint8)
assert not leaf.protected_detail(page,page[:,12:],registered,inset,20.)
for mark in ((240,240,240),(0,100,250)):
    marked = page.copy()
    marked[180:204,3:9] = mark
    assert leaf.protected_detail(marked,marked[:,12:],registered,inset,20.)
assert not leaf.check_sources(page,[],{},20.)
verified = {'status':'verified'}
assert booklet.verify_booklet_gaps('unused.png',[],600,verified,source_frames=registered,
                                  stitch={'path':'unused'}) is verified
print('Booklet leaf correction protects good pages, lettering and colour, and requires source coverage.')

# OpenCV may return a homography without any accepted correspondences.
import scan_paper_registration as registration
from unittest.mock import patch as registration_patch
texture=np.random.default_rng(42).integers(0,256,(900,900),dtype=np.uint8)
def empty_consensus(src, dst, *args):
    return np.eye(3), np.zeros((len(src),1),np.uint8)
with registration_patch.object(cv,'findHomography',side_effect=empty_consensus) as homography:
    assert registration.register_paper(texture,texture,np.ones_like(texture,bool)) is None
    assert homography.called
assert registration.register_paper(texture,texture,np.ones_like(texture,bool)) is not None
print('Empty registration consensus rejected safely and valid print registration preserved.')

# Coloured booklet backing. A single tile cannot validate an ambiguous margin,
# nor can a dark print stripe alone establish the edge of a second leaf.
from scan_booklet_backing import trace, witness, straight_gain, review_backing
def check_booklet_backing():
    ppm, pad = 24, 91
    band = np.full((127,240,3), (205,160,185), np.uint8)
    band[pad-6:] = 185
    valid = np.ones(band.shape[:2], bool)
    palette = cv.cvtColor(band[:1,:1], cv.COLOR_BGR2LAB)[0].astype(float)
    one = trace(band,valid,pad,ppm,palette)[:2]
    assert not witness([one],0,239,ppm)
    assert witness([one,one],0,239,ppm)
    assert not witness([one,one],0,240,ppm)
    assert not np.isfinite(trace(band,valid,pad,ppm,[])[0]).any()
    band[:pad-6] = 250
    assert not np.isfinite(trace(band,valid,pad,ppm)[0]).any()
    band[:pad-16] = (205,160,185)
    band[pad-16:pad-4] = 30
    assert not trace(band,valid,pad,ppm)[1].any()
    band[pad-16:pad-7] = 110
    assert trace(band,valid,pad,ppm)[1].all()
    d = np.full(240,20.)
    delta = np.full(valid.shape,15.)
    assert straight_gain([d,d-2],d,delta,pad,ppm)==12
    assert not straight_gain([d],d,delta,pad,ppm)
    assert not straight_gain([d,d+25],d,delta,pad,ppm)
    delta[pad-1,12] = 0
    assert not straight_gain([d,d],d,delta,pad,ppm)
    for result in [dict(status='verified'),dict(status='conflict',findings=[dict(kind='retained_backing')])]:
        assert review_backing(None,['a','b'],ppm,result,{'a':1},None) is result
check_booklet_backing()
print('Booklet backing, coverage, dark lip and conflicting edges checked.')
