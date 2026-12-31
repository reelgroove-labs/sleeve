"""Levelling and numbering of loose sheets (0.5.53). 1. A Discogs match with scale 0 is degenerate and decides no
orientation. 2. Small text on a large sheet is read on a piece at full resolution. 3. The n-th part with the same
name in scan order gets _n, also when two parts run at the same time."""
import os, sys, tempfile, types, numpy as np, cv2
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'Resources', 'Tools'))
import scan_facts_route as FR, scan_upright as RT, scan_discogs as SD

# 1. degenerate against real
img = np.full((400, 400, 3), 128, np.uint8)
SD.release_images = lambda url: (None, [img])
SD.matches = lambda small, photos, with_coverage=False: [(150, 0, np.float32([[0, 0, 300], [0, 0, 300]]), 0.0)]
assert FR.discogs_orientation(img, 'https://www.discogs.com/release/1') is None, 'degenerate match gave an orientation'
SD.matches = lambda small, photos, with_coverage=False: [(150, 0, np.float32([[0, -.5, 300], [.5, 0, 0]]), 0.6)]
assert FR.discogs_orientation(img, 'https://www.discogs.com/release/1') == (90, 150)

# Independent matches straddling 180 degrees agree. Every strong rival
# matters, even when the first two photos point in the same direction.
def photo(n, points, angle, coverage=.6):
    a=np.deg2rad(angle)
    return points,n,np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0]]),coverage
agree=[photo(0,100,179),photo(1,98,-179)]
assert SD.matched_orientation(agree)==(180,100)
assert SD.matched_orientation(agree+[photo(2,93,0)]) is None
assert SD.matched_orientation(agree+[photo(2,93,0,.03)])==(180,100)
hint=[photo(0,33,90)]
assert SD.matched_orientation(hint,True) is None
assert SD.matched_orientation(hint,True,allow_cd_hint=True)==(90,33)

# 2. small light text on dark paper, turned a quarter, on a sheet of 3600 px
sheet = np.full((3600, 3600, 3), 45, np.uint8)
lines = ['Well have you ever met a girl like me before', 'So when I woke up there were three of us this morning',
         'You sure know how to treat me well tonight', "Don't want no flowers don't need love and understanding"]
for row in range(1100, 2500, 46):
    cv2.putText(sheet, lines[row // 46 % 4], (900, row), cv2.FONT_HERSHEY_SIMPLEX, .9, (215, 205, 180), 2, cv2.LINE_AA)
turned = cv2.rotate(sheet, cv2.ROTATE_90_CLOCKWISE)          # this is how the sheet was scanned
p = os.path.join(tempfile.mkdtemp(), 'insert.png'); cv2.imwrite(p, turned)
got = RT.centre_tile_text(p)
assert got and got['rotate_clockwise'] == 270 and got['verdict'] == 'READABLE', got

# 3. fixed numbering in scan order
sys.path.insert(0, os.path.join(HERE, '..', 'Resources'))
import studio_bridge as B
cmds = []
class P:
    def __init__(self, cmd, **kw): cmds.append(cmd); self.stdout = types.SimpleNamespace(read=lambda: '{"part":"insert","verdict":"GOOD"}'); self.stderr = iter(()); self.pid = 0
    def wait(self): return 0
B.subprocess.Popen = P
out = tempfile.mkdtemp(); from pathlib import Path
for n in (1, 2):
    B.facts_part({}, 'insert', [f'/x/{n}.jpg'], Path(out), Path(out) / f'w{n}', None, 'vinyl', 300.0, None, n)
assert '--occurrence' not in cmds[0] and cmds[1][cmds[1].index('--occurrence') + 1] == '2', cmds
print('a degenerate Discogs match gives no orientation; small text reads at full resolution; sheets numbered in scan order')
