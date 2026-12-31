"""Exercise the search and final check at the printed CD orientation deadline."""
from pathlib import Path
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Resources/Tools'))
import scan_cd_opencv
import scan_disc_text_recovery as recovery


image=np.full((64,64,4),180,np.uint8)
rotated=image.copy()
metadata={'title':'Example'}
track=recovery.Print(115.137,2,.1,'gerichte trackregels')
opposite=recovery.Print(295.137,2,.1,'gerichte trackregels')
horizontal=recovery.Print(.087,2,.2,'gerichte trackregels')


def at_cutoff(final,first_hits=(track,),final_finishes_late=False):
    clock=SimpleNamespace(now=0.)
    attempts=[]

    def inspect(source,angle,release,detailed,*,deadline=math.inf,**options):
        attempts.append((source is rotated,angle,deadline))
        if source is rotated:
            if final_finishes_late:
                clock.now=56.
            return final,0
        if detailed:
            clock.now=deadline
            return first_hits,0
        return [],0

    with patch.object(recovery,'time',SimpleNamespace(monotonic=lambda:clock.now)), \
            patch.object(recovery,'PRINT_RECOVERY_SECONDS',56), \
            patch.object(recovery,'geometry_angles',return_value=[]), \
            patch.object(recovery,'inspect_pose',side_effect=inspect), \
            patch.object(scan_cd_opencv,'rotate_disc',return_value=rotated) as rotate:
        confirmed,reason=recovery.recover_print_orientation(image,metadata)
    return confirmed,reason,attempts,rotate.call_count


confirmed,reason,attempts,rotations=at_cutoff([horizontal])
assert reason is None and confirmed[0] is rotated and confirmed[1]==track.angle, (confirmed,reason)
assert math.isclose(confirmed[3],.087) and rotations==1, (confirmed,rotations)
assert (True,0,56) in attempts and all(end==44 for final,_,end in attempts if not final), attempts

confirmed,reason,_,rotations=at_cutoff([],first_hits=(track,opposite))
assert confirmed is None and rotations==0 and 'while looking' in reason, (confirmed,reason,rotations)

confirmed,reason,_,rotations=at_cutoff([])
assert confirmed is None and rotations==1 and 'could not confirm' in reason, (confirmed,reason,rotations)

confirmed,reason,_,rotations=at_cutoff([horizontal],final_finishes_late=True)
assert confirmed is None and rotations==1 and 'during the final check' in reason, (confirmed,reason,rotations)

release={'tracklist':[{'title':'Track one','position':'1'},{'title':'Track two','position':'2'}]}
photo_tilt=recovery.Print(359.18,2,.1,'gerichte trackregels')
headings=recovery.Print(359.18,2,.1,'artiest en titel')


def photo_check(before,after,rendered=rotated):
    def inspect(source,*args,**kwargs):
        return (after if source is rotated else before),0

    with patch.object(recovery,'inspect_pose',side_effect=inspect), \
            patch.object(scan_cd_opencv,'rotate_disc',return_value=rendered) as render:
        outcome=recovery.refine_photo_track_angle(image,release,lambda turn:scan_cd_opencv.rotate_disc(image,turn))
    return outcome,render.call_count


outcome,rotations=photo_check([photo_tilt],[horizontal])
assert outcome is not None and outcome[0] is rotated and rotations==1
assert math.isclose(outcome[1],-.82) and math.isclose(outcome[2],.087)
assert photo_check([horizontal],[horizontal])==(None,0)
assert photo_check([headings],[horizontal])==(None,0)
assert photo_check([photo_tilt],[headings])==(None,1)
assert photo_check([photo_tilt],[photo_tilt])==(None,1)
assert photo_check([recovery.Print(354,2,.1,'gerichte trackregels')],[horizontal])==(None,0)
assert photo_check([photo_tilt],[horizontal],rendered=rotated[:-1])==(None,1)

def credit_line(text, y):
    return recovery.Line(text, ((.2,y),(.65,y),(.65,y+.03),(.2,y+.03)))


credits = [credit_line('Produced by Alex for Example Music', .4),
           credit_line('Mastered by Pat for Example Studio', .45),
           credit_line('Copyright Example Music', .5)]


def check_credit_rotation(final_lines, residual):
    def fitted(view, angle, matches, basis):
        return recovery.Print(residual if view is rotated else 19.4, len(matches), .20, basis)

    with patch.object(recovery, 'geometry_angles', return_value=[20]), \
            patch.object(recovery, 'analysis_rotation', return_value=image), \
            patch.object(recovery, 'read_region', side_effect=[[], credits, final_lines]), \
            patch.object(recovery, 'native_angle', side_effect=fitted):
        return recovery.refine_photo_credit_angle(image, lambda angle: rotated)


credits_result = check_credit_rotation(credits, .08)
assert credits_result[0] is rotated and math.isclose(credits_result[1], 19.4)
assert check_credit_rotation(credits, .55) is None
assert check_credit_rotation(credits[1:], .08) is None

print('CD print deadline and photo checks passed')
