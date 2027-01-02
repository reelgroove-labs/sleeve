#!/usr/bin/env python3
"""Pre-test for a change in merging: which parts of the fixed test really change? For every part with more than one
scan only the choice 'which scan where' is computed at working scale, without a final image, two at a time. This is
done with the present code and with an earlier version (default the last commit), and the two maps are compared.
Maps are kept per version of the merge code.

quick.py [name ...] [--against REF] [--jobs N]

Ends with the releases that need the full test (reference.py run ...). A change outside merging (cutting, turning
upright) is not seen here; use the normal test for that."""
import argparse, concurrent.futures as CF, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from required_scans import require_cases

ROOT = Path(__file__).resolve().parents[2]
REF = json.loads(Path(__file__).with_name('reference.json').read_text())
SCANS = Path(os.environ.get('SLEEVE_TESTSCANS') or Path.home() / 'Desktop')
CACHE = Path.home() / 'Library/Caches/com.repriselabs.Sleeve/reference/choice'
STITCH_FILES = ('scan_stitch.py', 'scan_blend.py', 'scan_fields.py', 'scan_memory.py', 'scan_progress.py', 'scan_dpi.py', 'scan_edges.py', 'scan_cutout.py')
HOOK = """        if os.environ.get('STITCH_CHOICE_ONLY'):
            lab_=np.full(best.shape,255,np.uint8)
            for n_,k_ in enumerate(ks):lab_[(best==n_)&masks[k_]]=k_
            cv2.imwrite(os.environ['STITCH_CHOICE_ONLY'],lab_);sys.exit(0)
"""
BEST_LINE = "        if os.environ.get('STITCH_BEST'):"
DISC = ('sidea', 'sideb', 'sidec', 'sided', 'cd', 'cd1', 'cd2')


def code_hash(tools):
    h = hashlib.sha1()
    for f in STITCH_FILES:
        p = Path(tools) / f
        if p.exists():
            h.update(f.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def old_tools(ref, dest):
    """The merge code of an earlier version, with the pre-test hook added when it was not there yet."""
    revision = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--verify', '--end-of-options',
                               ref + '^{commit}'], capture_output=True, text=True)
    if revision.returncode:
        sys.exit(f'Cannot compare: unknown revision {ref}.')
    commit = revision.stdout.strip()
    for f in STITCH_FILES:
        r = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:Resources/Tools/{f}'], capture_output=True)
        if f == 'scan_stitch.py' and (r.returncode or not r.stdout.strip()):
            sys.exit(f'Cannot compare: missing scan_stitch.py in {ref}.')
        if r.returncode == 0:
            (dest / f).write_bytes(r.stdout)
    for f in (ROOT / 'Resources/Tools').glob('*.py'):          # other modules as they are now
        if not (dest / f.name).exists():
            shutil.copy2(f, dest / f.name)
    st = (dest / 'scan_stitch.py').read_text()
    if 'STITCH_CHOICE_ONLY' not in st:
        i = st.index(BEST_LINE); j = st.index('\n', i) + 1
        (dest / 'scan_stitch.py').write_text(st[:j] + HOOK + st[j:])


def parts(names):
    for c in require_cases(REF['cases'], SCANS, names, lambda s: len(s['files']) > 1):
        folder = SCANS / c['folder']
        for i, s in enumerate(c['slots']):
            if len(s['files']) > 1:
                yield c['name'], f"{i}_{s['part']}", s['part'], [str(folder / f) for f in s['files']]


def choice_map(tools, chash, name, tag, part, files):
    # A replaced TIFF or another source folder must invalidate a previous map.
    inputs = [(f, os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files]
    stamp = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:20]
    out = CACHE / chash / f'{name}__{tag}__{stamp}.png'
    if out.exists():
        return out, True
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='sleeve-quick-'))
    try:
        cmd = [sys.executable, str(Path(tools) / 'scan_stitch.py'), str(work / 'x.png'), *files, '--shape', 'raw', '--small']
        if part in DISC:
            cmd.append('--record-part')
        candidate = work / 'choice.png'
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, STITCH_CHOICE_ONLY=str(candidate)), timeout=3600)
        if r.returncode or not candidate.is_file():
            return f'no map ({(r.stderr or r.stdout).strip().splitlines()[-1:] })', False
        shutil.move(candidate, out)
        return out, False
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*'); p.add_argument('--against', default='HEAD'); p.add_argument('--jobs', type=int, default=2)   # 8 GB of memory: two at a time
    a = p.parse_args()
    t0 = time.time()
    todo = list(parts(a.names))
    new_tools = ROOT / 'Resources/Tools'; new_hash = code_hash(new_tools)
    with tempfile.TemporaryDirectory(prefix='sleeve-old-') as tmp:
        compare(todo, a, new_tools, new_hash, Path(tmp), t0)


def compare(todo, a, new_tools, new_hash, tmp, t0):
    import cv2, numpy as np
    old_tools(a.against, tmp)
    old_hash = code_hash(tmp)
    print(f'{len(todo)} parts; code now {new_hash}, {a.against} {old_hash}', flush=True)
    jobs = []
    with CF.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for x in todo:
            current = pool.submit(choice_map, new_tools, new_hash, *x)
            previous = current if old_hash == new_hash else pool.submit(choice_map, tmp, old_hash, *x)
            jobs.append((x, previous, current))
        changed = {}
        failed = 0
        for (name, tag, part, files), fo, fn in jobs:
            (po, co), (pn, cn) = fo.result(), fn.result()
            if isinstance(po, str) or isinstance(pn, str):
                print(f'  {name:24s} {tag:10s} FAILED  {po if isinstance(po, str) else pn}', flush=True)
                failed += 1
                continue
            mo, mn = cv2.imread(str(po), 0), cv2.imread(str(pn), 0)
            if mo is None or mn is None or not (mo != 255).any() or not (mn != 255).any():
                print(f'  {name} {tag} FAILED: unreadable or empty map', flush=True)
                failed += 1
                continue
            if mo.shape != mn.shape:
                print(f'  {name:24s} {tag:10s} CANVAS DIFFERS (alignment changed)', flush=True); changed.setdefault(name, []).append(tag); continue
            covered = (mo != 255) | (mn != 255)
            frac = float((mo[covered] != mn[covered]).mean())
            mark = 'CHANGED' if frac > 0.002 else 'same'
            print(f'  {name:24s} {tag:10s} {mark:8s} {100 * frac:5.2f}% of the canvas from another scan', flush=True)
            if frac > 0.002:
                changed.setdefault(name, []).append(tag)
    print(f'({time.time() - t0:.0f} s)')
    if failed or not jobs:
        sys.exit(f'Incomplete comparison: {failed} failed, {len(jobs)} requested.')
    if changed:
        print('Full test needed for: ' + ' '.join(changed))
        print('  python3 Tests/facts/reference.py run ' + ' '.join(changed))
    else:
        print('No part chooses its scans differently: the stitch change does not change these releases.')


if __name__ == '__main__':
    main()
