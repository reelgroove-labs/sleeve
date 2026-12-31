"""Reprocessing a saved side must preserve the measured label and opening."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources'))
import studio_bridge as bridge
import scan_facts_route as route
from scan_label import exported_spindle_diameter
from scan_vinyl_final import audit_export


with tempfile.TemporaryDirectory() as td, patch.object(bridge,'emit'):
    root=Path(td).resolve()
    original=root/'original'
    original.mkdir()
    side=original/'record.png'
    dpi=300
    pm=dpi/25.4
    n=round(140*pm)
    y,x=np.ogrid[:n,:n]
    r=np.hypot(x-n/2,y-n/2)
    pixels=np.empty((n,n,4),np.uint8)
    pixels[:,:,:3]=229
    pixels[r<50.6*pm,:3]=[48,44,42]
    pixels[r<3.6*pm,:3]=245
    pixels[:,:,3]=np.rint(255*np.clip((r-3.7*pm)/3.2+.5,0,1))
    Image.fromarray(pixels).save(side,dpi=(dpi,dpi))
    parent=dict(part='sideb',path=str(side),dpi=dpi,verdict='GOOD',
                applied='paper label rim enlarged 1 mm',
                vinyl_label_spindle=dict(diameter_mm=7.4,coverage=.98))
    report=original/'Studio-processing.json'
    report.write_text(json.dumps(dict(route='facts',format='vinyl',release_dpi=dpi,results=[parent])))
    snapshot=side.read_bytes(),report.read_bytes()
    route.save_decision(original,[str(side)],'labelb',{'rotate':0})
    request=dict(format='auto',output=str(root),rerunPart='labelb',earlier=[str(side)])
    bridge.scan(request,[dict(path=str(side),part='labelb')],root/'work')
    rerun,=root.glob('Scans */Studio-processing.json')
    label,=json.loads(rerun.read_text())['results']
    assert label['verdict']=='GOOD',label
    assert abs(label['diameter_mm']-99.2)<.5,label
    assert abs(exported_spindle_diameter(label['path'],dpi)-7.4)<.02
    assert label['vinyl_export_check']['status']=='checked'
    # The second decision runs in a different folder from the parent.
    with patch.object(bridge,'review_saved_vinyl',wraps=bridge.review_saved_vinyl) as review:
        bridge.facts_decide(dict(request,part='labelb',scans=[str(side)],path=label['path'],
                                 choice='rotate90'),root/'work')
        rotated=review.call_args.args[0]
        assert rotated['verdict']=='GOOD' and rotated['decision']=={'rotate':90},rotated
        assert rotated['vinyl_export_check']['status']=='checked'
        assert abs(rotated['diameter_mm']-label['diameter_mm'])<.01
        assert abs(exported_spindle_diameter(rotated['path'],dpi)-7.4)<.02
    assert snapshot==(side.read_bytes(),report.read_bytes())
    assert bridge.label_parent('labela',[str(side)]) is None
    assert bridge.label_parent('labelb',[str(side),str(side)]) is None
    assert bridge.label_parent('labelb',[str(root/side.name)]) is None

    # Even if the old record is the suspect member of the pair, show
    # the mismatch on this retry without rewriting the previous verdict.
    retry=dict(label)
    with patch('scan_label.exported_spindle_diameter',side_effect=[7.4,7.9]) as read:
        bridge.verify_reprocessed_opening(retry,parent)
    assert read.call_count==2 and retry['verdict']=='DOUBT'
    assert retry['unconfirmed_spindle_difference']==dict(record_mm=7.9,label_mm=7.4)
    assert parent==json.loads(report.read_text())['results'][0]

    # A registered donor describes a measurement in the target scan's
    # coordinates. Even two scans with the same name must not be confused.
    donor=original/'scan.tif'
    target=root/'scan.tif'
    Image.new('RGB',(480,480),'red').save(donor)
    raw=Image.new('RGB',(480,480),(235,235,235))
    ring=ImageDraw.Draw(raw)
    ring.ellipse((166,166,314,314),fill=(77,77,77))
    ring.ellipse((171,171,309,309),fill=(215,215,215))
    raw.save(target)
    path=root/'loose.png'
    im=Image.new('RGBA',(400,400))
    pen=ImageDraw.Draw(im)
    pen.ellipse((0,0,399,399),fill='black')
    pen.ellipse((132,132,268,268),fill=(0,0,0,0))
    im.save(path)
    item=dict(part='labela',path=str(path),dpi=508,verdict='GOOD',
              scans=[str(donor),str(target)],source_spindle=[240,240,68.5,.9],
              spindle_source=donor.name,spindle_target=str(target))
    assert 'larger' in audit_export(item)
    assert abs(item['vinyl_export_check']['outer_lip_mm']-7.4)<.1
    item.pop('spindle_target')
    assert 'Cannot identify' in audit_export(item)
    item.update(scans=[str(target)])
    assert 'larger' in audit_export(item)
    item.update(scans=[str(donor)])
    assert audit_export(item) is None
print('PASS: reprocessing, rotation, source identity and opening size')
