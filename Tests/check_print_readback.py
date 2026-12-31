"""Only accept a corroborated, unambiguous reading on undecided paper."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_print_readback as read
from scan_round_print import round_print_opening

im=np.zeros((400,400,4),np.uint8)
def line(word,y=10):
    return ({word},(10,y,290,y+20))
title=[line('letters')]
names=[line('second')]
for q in range(4):
    reads=[[] for _ in range(8)]
    reads[q]=reads[q+4]=title
    with patch.object(read,'_read',side_effect=reads+[names]):
        assert read.card_turn(im)[0]==q*90
    with patch.object(read,'_read',side_effect=reads+[title]):
        assert read.card_turn(im) is None
    reads[(q+2)%4]=names
    with patch.object(read,'_read',side_effect=reads):
        assert read.card_turn(im) is None
with patch.object(read,'_read',return_value=None):
    assert read.card_turn(im) is None
    assert read.round_turn(im,60) is None
lines=[line('first',100),line('second',141),line('third',185)]
for slopes,ok in [([1.2,1.3,1.4,0.,.1,0.],True),([1.,2.,-3.],False),([2.,2.,2.,1.,1.,1.],False)]:
    with patch.object(read,'_read',return_value=lines),patch('scan_upright.line_angle',side_effect=slopes):
        measured=read.round_turn(im,40)
        assert (measured is not None)==ok
        if ok:assert measured[0]==38.7
# An unpunched white disk and an evenly shaded print have no opposing light arc.
ppm=20
y,x=np.mgrid[-220:220,-220:220]/ppm
r=np.hypot(x,y)
for shaded in [False,True]:
    level=np.where(r<7.6,244.,40.)
    if shaded:level-=np.where(r<7.6,80*np.exp(-((r-7.6)/.31)**2),0)
    paper=np.repeat(level.astype('uint8')[:,:,None],3,axis=2)
    assert round_print_opening(paper,(220,220,200),ppm) is None
print('Print orientation and opening safeguards passed')
