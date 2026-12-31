"""Source-only checks for two-sided fold evidence, edge shadow and caption clearance."""
from pathlib import Path
import sys
import numpy as np
import cv2 as cv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
from scan_card_transition import mixed_shadow, reversed_fold, finish_card
from scan_card_text_edge import intact_lower_type

ppm = 24
width = 2900
zero = 46
band = np.full((95,width,3),(140,206,240),np.uint8)
assert reversed_fold(band,zero,ppm) is None
band[zero-3:zero+13] = 241
band[zero+13:] = 48
assert reversed_fold(band,zero,ppm) is None
band[zero-3:zero+13,width//2:] = 112
band[zero+13:,width//2:] = 246
line, support = reversed_fold(band,zero,ppm)
assert max(abs(line-zero-13))<1 and support>.9
bad = band.copy()
bad[:,width//2:] = np.roll(bad[:,width//2:],8,axis=0)
assert reversed_fold(bad,zero,ppm) is None
band[:zero-3]=215
assert reversed_fold(band,zero,ppm) is None
band[:zero-16]=(195,150,180)
band[zero-16:zero+4] = 15
band[zero+4:]=210
assert mixed_shadow(band,zero,ppm) is None
band[zero+4:,width//4:3*width//4]=29
line,support=mixed_shadow(band,zero,ppm)
assert np.max(abs(line-zero-4))<1
band[:zero-16]=180
assert mixed_shadow(band,zero,ppm) is None
report=dict(status='unmeasured',unmeasured=[dict(side='bottom')])
assert finish_card(None,['raw'],600,report,['bottom'],back=True) is report
assert intact_lower_type(None,['raw'],600,[dict(side='bottom',kind='possible_clipped_print')]) is None
print('Fold, conflicting transitions, uncoloured background, dark shadow, protected edge and clipping checks passed.')

# A fit is only evidence for the measured interval, never another side.
from scan_card_transition import resolve_transition
proof=dict(side='right',span_px=[10,2800])
local=dict(kind='missing_paper',side='right',span_px=[110,850])
for kind in ('retained_backing','missing_paper','rounded_notch'):
    for side,span in [('left',[120,220]),('right',[1,110])]:
        issue=dict(kind=kind,side=side,span_px=span)
        result=resolve_transition(dict(findings=[local,issue],unmeasured=[]),'right',proof)
        assert result['status']=='conflict' and result['findings']==[issue]
for kind in ('retained_backing','rounded_notch'):
    issue=dict(local,kind=kind)
    assert resolve_transition(dict(findings=[issue],unmeasured=[]),'right',proof)['status']=='conflict'
gap=dict(side='top',span_px=[2130,2380])
result=resolve_transition(dict(findings=[local],unmeasured=[gap]),'right',proof)
assert result['status']=='unmeasured' and result['unmeasured']==[gap] and not result['findings']
assert resolve_transition(dict(findings=[local],unmeasured=[]),'right',proof)['status']=='verified'
print('Local evidence preserves unrelated findings, corner gaps and notch warnings.')

# A shadow and two OCR boxes at one corner are not by themselves proof.
from scan_card_text_edge import intact_corner_type
from unittest.mock import patch
import tempfile
with tempfile.TemporaryDirectory() as folder:
    file=Path(folder)/'card.png'
    caption=np.full((300,300,4),255,np.uint8)
    caption[:,:,3]=0
    caption[:290,:295,3]=255
    caption[:290,294,3]=180
    caption[:,289:296,:3]=np.array([192,182,175,160,148,106,55],np.uint8)[None,:,None]
    caption[258:275,292:294,:3]=[35,35,35]
    marks=[dict(side='right',span_px=[258,289],text='caption',kind='tight_margin',source_glyph_gap_mm=.06),
           dict(side='bottom',span_px=[100,294],text='caption',kind='tight_margin',source_glyph_gap_mm=.09)]
    source=(caption[:,:,:3].copy(),np.ones((300,300),bool),0)
    def verify(pic,notes=marks):
        assert cv.imwrite(str(file),pic)
        return intact_corner_type(file,['source'],600,notes)
    with patch('scan_paper_border_review.observations',return_value=(None,source)), \
         patch('scan_card_text_edge.intact_lower_type',return_value=[3]) as rest:
        assert verify(caption)
        assert not verify(caption,[dict(marks[0],kind='possible_clipped_print'),marks[1]])
        assert not verify(caption,[dict(marks[0],text='different'),marks[1]])
        for damage in (slice(258,262),slice(265,268),slice(272,275)):
            damaged=caption.copy()
            damaged[damage,292:294,:3]=150
            assert not verify(damaged)
        cut=caption.copy()
        cut[:,293:,3]=0
        assert not verify(cut)
        faded=caption.copy()
        faded[260,292:294,3]=100
        assert not verify(faded)
        rest.return_value=None
        assert not verify(caption)
print('Corner caption: intact, clipped, missing endpoints, broken or faded strokes and unverified bottom.')
