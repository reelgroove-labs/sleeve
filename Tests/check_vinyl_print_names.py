"""Discogs print colours and titles do not identify the vinyl colour."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_name as n
import scan_release as r
with patch.dict(os.environ, SLEEVE_NAME_TEMPLATE=''):
    for text,expected in [('Gold Text','black'),('Gold','gold'),('Gold Vinyl, Black Text','gold'),
                          ('White lettering / Transparent Red','red'),('Gold Text, Blue','blue'),
                          ('Black Vinyl / GOLD  TEXT','black'),('Gold-Text','black')]:
        data=dict(title='White Nights',year=2000,formats=[dict(name='Vinyl',text=text)])
        url='https://www.discogs.com/release/1'
        with patch.object(n,'get',return_value=data):
            info=r.info(url)
            assert info['colour']==expected and text in info['formatText'],info
            assert n.release_name(url,'front').endswith('_'+expected+'_front')
            if 'Transparent' in text:
                assert info['transparent']=='yes'
print('Vinyl format and names OK')
