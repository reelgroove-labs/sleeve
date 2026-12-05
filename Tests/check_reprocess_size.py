"""Reprocess Part on one record side (0.5.74). Side A and B of one record are equally large, as in the full run: a side
made again that comes out more than 0.3 mm larger than its other side gets the size of that side. The other side itself
never changes, also not when the new side is smaller. Synthetic: discs at 100 dpi, the earlier run 294.6 mm per side."""
import hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources')
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, 'Tools'))
import studio_bridge as B, scan_facts as SF
dpi = 100.0; root = Path(tempfile.mkdtemp())
def disc(mm, path):
    n = int(round(mm * dpi / 25.4)); a = np.zeros((n, n, 4), np.uint8); a[..., :3] = (40, 160, 60); a[..., 3] = SF.soft_disc(n, n / 2)
    Image.fromarray(a, 'RGBA').save(path, dpi=(dpi, dpi)); return round(n / dpi * 25.4, 1)
run = root / 'run'; run.mkdir()
size = disc(294.6, run / 'x_sidea.png'); disc(294.6, run / 'x_sideb.png')
(run / 'Studio-processing.json').write_text(json.dumps({'action': 'scan', 'route': 'facts', 'format': 'vinyl', 'release_dpi': dpi, 'results': [
    {'part': p, 'path': str(run / f'x_{p}.png'), 'size_mm': [size, size], 'dpi': dpi} for p in ('sidea', 'sideb')]}))
mate = run / 'x_sideb.png'; before = hashlib.sha256(mate.read_bytes()).hexdigest()
B.emit = lambda *a, **k: None
def again(mm):
    """Side A made again at mm; returns the result and the width of the new file in pixels."""
    made = root / f'made-{mm}.png'; real = disc(mm, made)
    def part(req, part, files, output, work, *args, **kwargs):
        path = Path(output) / 'x_sidea.png'; shutil.copy(made, path)
        return {'part': part, 'path': str(path), 'verdict': 'GOOD', 'why': [], 'size_mm': [real, real], 'dpi': dpi}
    B.facts_part = part; B.JOB_OUTPUTS.clear()
    out = root / f'out-{mm}'; out.mkdir(); work = root / f'work-{mm}'; work.mkdir()
    B.scan({'output': str(out), 'format': 'vinyl', 'rerunPart': 'sidea', 'earlier': [str(run / 'x_sidea.png')]}, [{'path': str(root / 'scan.tif'), 'part': 'sidea'}], work)
    result = json.loads(next(out.glob('*/Studio-processing.json')).read_text())['results'][0]
    with Image.open(result['path']) as im: return result, im.size[0]
with Image.open(mate) as im: width = im.size[0]
big, big_px = again(295.3)
assert big_px == width and big['size_mm'][0] == size, (big_px, width, big['size_mm'])
assert 'cut to the size of side B' in big.get('applied', ''), big.get('applied')
small, small_px = again(293.9)
assert small_px < width and 'cut to the size' not in (small.get('applied') or ''), small
assert hashlib.sha256(mate.read_bytes()).hexdigest() == before, 'the other side changed'
shutil.rmtree(root)
print(f'Reprocess Part, one record one size: A 295.3 -> {big["size_mm"][0]} mm like B; a smaller A and side B stay as they are.')
