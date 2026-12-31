"""Vinyl checks at the boundaries between processing, reruns and export."""
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1] / 'Resources'
sys.path[:0] = [str(root), str(root / 'Tools')]
import studio_bridge as bridge
import scan_upright as upright
import scan_vinyl_overlap as overlap

def part(name):
    return dict(part=name, verdict='GOOD', choices=[], why=[], dpi=254,
                path=str(folder / (name+'.png')), scans=['a.tif','b.tif'])

def disc(name, radius, mm=40):
    row = part(name)
    row['size_mm'] = [mm, mm]
    n = mm*10
    im = Image.new('RGBA',(n,n),'black')
    if radius:
        a,b = n//2-radius,n//2+radius
        ImageDraw.Draw(im).ellipse((a,a,b,b),fill=(0,0,0,0))
    im.save(row['path'],dpi=(254,254))
    return row

with tempfile.TemporaryDirectory() as tmp, patch.object(bridge,'emit'):
    folder = Path(tmp)
    (folder/'Studio-processing.json').write_text(json.dumps(dict(route='facts',format='vinyl',release_dpi=600)))
    req = dict(format='auto',earlier=[str(folder/'x_sidea.png')],rerunPart='sidea')
    assert bridge.earlier_facts(dict(req,format='cd'))[0]['format']=='cd'
    with patch.object(bridge,'job_folder',return_value=folder), patch.object(
            bridge,'facts_part',return_value=part('sidea')) as process, patch.object(
            bridge,'verify_vinyl_spindle',return_value=None) as verify:
        bridge.scan(req,[dict(part='sidea',path='side.tif')],folder)
        assert process.call_args.args[6:8]==('vinyl',600)
        verify.assert_called_once()

    for known in (0,1):
        pair = [disc('sidea',37),disc('labela',43)]
        pair[known]['vinyl_label_spindle'] = dict(source='TIFF',diameter_mm=[7.5,8.7][known])
        assert bridge.verify_vinyl_spindle(pair[known]) is None
        warnings = list(bridge.check_record_and_label_openings(pair))
        assert len(warnings)==1 and warnings[0][0] is pair[1-known]
        assert pair[known]['verdict']=='GOOD' and pair[1-known]['verdict']=='DOUBT'
    for radius,expected in [(37,'GOOD'),(38,'GOOD'),(None,'DOUBT')]:
        pair = [disc('sidea',37),disc('labela',radius)]
        list(bridge.check_record_and_label_openings(pair))
        assert pair[0]['verdict']=='GOOD' and pair[1]['verdict']==expected

    # Rounded values in a prior report must not conceal a changed PNG.
    pair = [disc('sidea',37),disc('labela',43)]
    pair[0]['vinyl_label_spindle']=dict(source='TIFF',diameter_mm=7.5)
    for item in pair:
        item['vinyl_spindle_audit']=dict(source_mm=7.5,png_mm=7.5)
    warnings=list(bridge.check_record_and_label_openings(pair))
    assert len(warnings)==1 and warnings[0][0] is pair[1]
    # 0.252 mm exceeds the limit, though both readings round to a
    # difference of exactly 0.25 mm. Read each saved file only once.
    pair = [disc('sidea',37),disc('labela',37)]
    for item in pair:item.update(dpi=600,vinyl_label_spindle=dict(source='TIFF',diameter_mm=7.5))
    fresh={}
    with patch('scan_label.exported_spindle_diameter',side_effect=[7.499,7.751]) as read:
        for item in pair:bridge.verify_vinyl_spindle(item,measurements=fresh)
        warnings=list(bridge.check_record_and_label_openings(pair,measurements=fresh))
        assert read.call_count==2 and len(warnings)==1 and warnings[0][0] is pair[1]

    a,b = disc('sidea',37,295),disc('sideb',37,290)
    before=Path(a['path']).read_bytes()
    assert bridge.same_record_size({'sidea':[a],'sideb':[b]})==[a]
    assert a['verdict']=='DOUBT' and b['verdict']=='GOOD' and Path(a['path']).read_bytes()==before
    b['size_mm']=[294.7,294.7]
    assert not bridge.same_record_size({'sidea':[a],'sideb':[b]})

    for exception in (True,False):
        jacket = dict(part('front'),crop_backend='opencv_vinyl_jacket')
        with patch.object(overlap.cv,'imread',side_effect=OSError('missing') if exception else [np.zeros((400,400,3),np.uint8),None,None]):
            bridge.verify_vinyl_jacket(jacket)
        assert jacket['verdict']=='DOUBT' and jacket['why'] and 'vinyl_overlap_audit' not in jacket

    # A proposal alone cannot authorize a rotation. Two copies of the
    # same artist/title or the same track still do not count as two rows.
    track = dict(text='First song',box=(100,150,360,172),direction=18)
    repeated = dict(track,box=(100,200,360,222))
    with patch.object(upright,'label_lines',return_value=[track,repeated]),patch.object(upright,'line_angle',return_value=0):
        assert upright.wide_label_turn(np.zeros((500,500,3),np.uint8),
            ['Artist','Album','First song','Other song'],[track,repeated]) is None
# A late warning can update the original result in place. The UI must see
# the same verdict and reasons that are stored in the processing report.
with patch.object(bridge,'EVENT_STREAM',io.StringIO()) as events, patch.object(bridge,'JOB_OUTPUTS',{}):
    a=part('labelb')
    b=part('sideb')
    bridge.emit('outputs',files=[bridge.facts_file(a),bridge.facts_file(b)])
    bridge.incomplete_check(a,'Check the saved opening.')
    bridge.send_final_changes([bridge.facts_file(a),bridge.facts_file(b)])
    bridge.incomplete_check(a,'Check the paper edge.')
    bridge.send_final_changes([bridge.facts_file(a),bridge.facts_file(b)])
    bridge.send_final_changes([bridge.facts_file(a),bridge.facts_file(b)])
    updates=[json.loads(line)['files'] for line in events.getvalue().splitlines()]
    assert [len(row) for row in updates]==[2,1,1]
    assert updates[0][0]['verdict']=='GOOD' and updates[1][0]['verdict']=='DOUBT'
    assert updates[-1]==[bridge.facts_file(a)]

def review_panel(item,**options):
    if item['part']=='insert_left':
        bridge.incomplete_check(item,'Check left edge.')

spread=part('inside')
spread['panels']=[dict(part='insert_'+side,path=side+'.png') for side in ('left','right')]
with patch.object(bridge,'verify_paper_file',side_effect=review_panel):
    for _ in range(2):
        bridge.verify_source_result(spread,'vinyl')
        left,right=bridge.paper_files(spread)
        assert left['verdict']=='DOUBT' and left['why']==['Check left edge.']
        assert right['verdict']=='GOOD' and not right['why']
        assert not spread['why'] and not spread['choices']

print('Vinyl rerun, final verdicts, panels, openings, sizes, unavailable overlap and ambiguous reading passed.')
