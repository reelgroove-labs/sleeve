#!/usr/bin/env python3
"""Fixed test for the facts route: make approved releases again and compare. Every release in reference.json has its
scans, slots, Discogs link and, per part, the recorded outcome: verdict, size in mm, orientation and a small image
print. 'run' makes the release again through the bridge (the same way as the app) and reports every difference.

reference.py list    which releases there are, and whether their scans are on this Mac
reference.py run [name ...]    make and compare (without a name: all fast ones)
  [--large]    also the large releases (1200 dpi, slow, needs about 5 GB free)
  [--keep DIR]    keep the images in DIR
reference.py run ... --covers    only sleeves and sheets (when quick.py says records and CDs are equal)
reference.py ... [--no-cache]    always merge again (default: merged images from the cache while the merge code is
equal)
reference.py record name ... [--approved]    record the present outcome (--approved after the owner's approval)

The scans are outside the repository: folder SLEEVE_TESTSCANS (default ~/Desktop).
Missing inputs, empty results and differences fail the test."""
import argparse, datetime, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from required_scans import require_cases

ROOT = Path(os.environ.get('SLEEVE_REFERENCE_ROOT') or Path(__file__).resolve().parents[2])   # test another version: folder with Resources/ and build.sh
REF = Path(__file__).with_name('reference.json')
SCANS = Path(os.environ.get('SLEEVE_TESTSCANS') or Path.home() / 'Desktop')
SIZE_MM = 0.3            # a size may differ this much (measuring noise of the edges)
ANGLE = 1.0              # degrees: the orientation of a record or CD may differ this much
THUMB = 24               # image print: 24 x 24 grey levels
THUMB_DIFF = 6.0         # mean difference (0-255) above which the image really differs
CACHE_STITCH = Path.home() / 'Library/Caches/com.repriselabs.Sleeve/reference/stitch'   # reuse merged images while the merge code is equal (--no-cache: off)
REMEMBERED = ('.sleeve-references.json', '.sleeve-decisions.json', '.sleeve-release.json', '.sleeve-glass.json')


def version():
    """Version under test: build.sh in the repository, or Info.plist in a built app (Contents)."""
    for f in (ROOT / 'build.sh', ROOT / 'Info.plist'):
        if f.exists():
            m = re.search(r'CFBundleShortVersionString</key>\s*<string>([^<]+)', f.read_text(errors='ignore'))
            if m:
                return m[1]
    return '?'


def key(part, files):
    return part + '|' + '|'.join(sorted(os.path.basename(f) for f in files))


def thumb(path):
    """Small image print: catches another orientation or a shifted cut, also when the size is equal."""
    import cv2, numpy as np
    # OpenCV also opens other formats renamed to .png, and some decoders
    # accept truncated files when the final image rows are still present.
    with open(path, 'rb') as image:
        if image.read(8) != b'\x89PNG\r\n\x1a\n':
            return None
        image.seek(-12, os.SEEK_END)
        if image.read() != b'\x00\x00\x00\x00IEND\xae\x42\x60\x82':
            return None
    try:
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255
        im = (im[:, :, :3] * a + 128 * (1 - a)).astype(np.uint8)
    g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(int).ravel().tolist()


SIDES = ('sidea', 'sideb', 'sidec', 'sided')
LABELS = {'label' + side[-1]: side for side in SIDES}
DISC_PARTS = (*SIDES, *LABELS, 'cd', 'cd1', 'cd2')


def slot_id(part, files):
    """Same filenames in another folder are not the requested scans."""
    return part, tuple(sorted(Path(f).resolve() for f in files))


def read_outputs(report, requested, expected):
    """Check the actual job, independently of any saved (possibly incomplete) reference."""
    results = json.loads(report.read_text())['results']
    if not isinstance(results, list) or not results:
        raise ValueError('no results')
    pending = set(requested)
    if len(pending) != len(requested):
        raise ValueError('duplicate requested slot')
    # Vinyl can also export one label per side, either from one of that
    # side's raw scans or from its stitched PNG. It cannot replace the side.
    by_side = {r['part']: r for r in results if r['part'] in SIDES}
    derived = set(LABELS) - {part for part, _ in requested}
    seen_files, got = set(), {}
    for r in results:
        part, scans = r['part'], r['scans']
        if not isinstance(scans, list) or not scans or not all(isinstance(s, str) and s for s in scans):
            raise ValueError(f'missing source scans for {part}')
        k = key(part, scans)
        if k in got:
            raise ValueError(f'duplicate output for {part}')
        slot = slot_id(part, scans)
        if slot in pending:
            pending.remove(slot)
        elif part in derived and LABELS[part] in by_side:
            parent = by_side[LABELS[part]]
            if len(scans) != 1 or slot[1][0] not in {Path(p).resolve() for p in [*parent['scans'], parent['path']]}:
                raise ValueError(f'unrelated label source for {part}')
            derived.remove(part)
        else:
            raise ValueError(f'unrequested part or incorrect scans for {part}: {scans}')
        if r.get('partial') or r.get('verdict') not in ('GOOD', 'DOUBT'):
            raise ValueError(f'incomplete output for {part}')
        panels = r.get('panels') or []
        if not isinstance(panels, list) or len(panels) < expected.get(k, 0):
            raise ValueError(f'missing panels for {part}')
        prints = []
        for panel in panels or [r]:
            if panel.get('partial') or panel.get('verdict', r['verdict']) not in ('GOOD', 'DOUBT'):
                raise ValueError(f'incomplete panel for {part}')
            path = Path(panel['path']).resolve()
            if path.parent != report.parent.resolve() or path.suffix.lower() != '.png' or not path.is_file():
                raise ValueError(f'missing or unrelated PNG for {part}: {path}')
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in seen_files:
                raise ValueError(f'duplicate PNG for {part}: {path}')
            seen_files.add(identity)
            image = thumb(path)
            if not image:
                raise ValueError(f'unreadable PNG for {part}: {path}')
            prints.append(image)
        got[k] = {
            'part': part, 'files': sorted(os.path.basename(f) for f in scans),
            'verdict': r['verdict'], 'size_mm': r.get('size_mm'), 'panels': len(panels),
            'rotate': (r.get('upright') or {}).get('rotate_clockwise'), 'why': r.get('why', []),
            'applied': r.get('applied', ''), 'thumb': prints[0]}
        if len(prints) > 1:
            got[k]['additional_thumbs'] = prints[1:]
    if pending:
        missing = [key(part, scans) for part, scans in sorted(pending)]
        raise ValueError('missing results: ' + ', '.join(missing))
    return got


def make(case, keep=None, sleeves_only=False):
    """Make the release through the bridge; returns {key: outcome} or an error message (str)."""
    folder = SCANS / case['folder']
    rows, requested = [], []
    for i, slot in enumerate(case['slots']):
        if sleeves_only and slot['part'] in DISC_PARTS:
            continue                                       # --covers: do not make records and CDs (pre-test: unchanged)
        requested.append(slot_id(slot['part'], [folder / f for f in slot['files']]))
        for f in slot['files']:
            if not (folder / f).is_file():
                return f'scans not on this Mac: {folder / f}'
            rows.append({'path': str(folder / f), 'part': slot['part'], 'group': f'g{i}', 'reference': False, 'partial': False, 'source': ''})
    if not rows:
        return 'no scans selected'
    saved = {n: (folder / n).read_bytes() for n in REMEMBERED if (folder / n).exists()}
    for n in ('.sleeve-decisions.json',):               # the test measures the facts, not earlier decisions
        if (folder / n).exists():
            (folder / n).unlink()
    work = Path(tempfile.mkdtemp(prefix='sleeve-reference-'))
    try:
        out = work / 'out'; out.mkdir()
        req = {'action': 'scan', 'inputs': rows, 'discogs': case.get('discogs', ''), 'variant': '', 'useNames': True,
               'format': case.get('format', 'auto'), 'packaging': case.get('packaging', 'auto'), 'year': '', 'output': str(out)}
        (work / 'request.json').write_text(json.dumps(req))
        env = dict(os.environ)
        if CACHE_STITCH:
            env['SLEEVE_STITCH_CACHE'] = str(CACHE_STITCH)
        p = subprocess.run([sys.executable, str(ROOT / 'Resources/studio_bridge.py'), str(work / 'request.json')],
                           capture_output=True, text=True, timeout=3 * 3600, env=env)
        found = list(out.glob('*/Studio-processing.json'))
        if p.returncode or len(found) != 1:
            last = [json.loads(s).get('message', '') for s in p.stdout.splitlines() if s.startswith('{"event": "error"')]
            return 'nothing made: ' + (last[-1] if last else (p.stderr or p.stdout)[-300:])
        expected = {key(e['part'], e['files']): e.get('panels', 0) for e in case.get('expect', [])}
        try:
            got = read_outputs(found[0], requested, expected)
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
            return f'invalid processing result: {error}'
        if keep:
            dest = Path(keep) / case['name']; dest.mkdir(parents=True, exist_ok=True)
            for f in found[0].parent.iterdir():
                shutil.copy2(f, dest / f.name)
        return got
    finally:
        shutil.rmtree(work, ignore_errors=True)
        for n in REMEMBERED:                               # the folder with scans stays as it was
            if n in saved:
                (folder / n).write_bytes(saved[n])
            elif (folder / n).exists():
                (folder / n).unlink()


def angle_diff(a, b):
    return abs(((float(a) - float(b) + 180) % 360) - 180)


def compare(want, got):
    """Differences between the recorded and the new outcome of one part (list of texts)."""
    out = []
    if want['verdict'] != got['verdict']:
        out.append(f"verdict {want['verdict']} -> {got['verdict']}" + (f" ({'; '.join(got['why'])[:160]})" if got['why'] else ''))
    if (want.get('size_mm') is None) != (got.get('size_mm') is None):
        out.append(f"size {want.get('size_mm')} -> {got.get('size_mm')}")
    elif want.get('size_mm') and max(abs(a - b) for a, b in zip(want['size_mm'], got['size_mm'])) > SIZE_MM:
        out.append(f"size {want['size_mm']} -> {got['size_mm']} mm")
    if want.get('panels', 0) != got.get('panels', 0):
        out.append(f"panels {want.get('panels', 0)} -> {got.get('panels', 0)}")
    wr, gr = want.get('rotate'), got.get('rotate')
    if (wr is None) != (gr is None) or (wr is not None and angle_diff(wr, gr) > ANGLE):
        out.append(f'upright {wr} -> {gr} degrees')
    # Existing references only stored the first panel. New records cover all panels.
    current = [got['thumb'], *got.get('additional_thumbs', [])]
    for i, old in enumerate([want.get('thumb'), *want.get('additional_thumbs', [])]):
        if not old or i >= len(current) or len(old) != len(current[i]):
            out.append(f'missing or invalid image comparison for panel {i + 1}')
            continue
        d = sum(abs(a - b) for a, b in zip(old, current[i])) / len(old)
        if d > THUMB_DIFF:
            out.append(f'image {i + 1} differs (mean {d:.1f} of 255): look at it')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['list', 'run', 'record']); p.add_argument('names', nargs='*')
    p.add_argument('--large', action='store_true'); p.add_argument('--keep'); p.add_argument('--approved', action='store_true')
    p.add_argument('--no-cache', action='store_true', help='always merge again (do not reuse merged images)')
    p.add_argument('--covers', action='store_true', help='only sleeves and sheets (records and CDs not made; use when quick.py says they are unchanged)')
    a = p.parse_args()
    global CACHE_STITCH
    if a.no_cache:
        CACHE_STITCH = None
    data = json.loads(REF.read_text())
    cases = {c['name']: c for c in data['cases']}
    unknown = [n for n in a.names if n not in cases]
    if unknown:
        sys.exit('unknown release: ' + ', '.join(unknown) + '. Known: ' + ', '.join(cases))
    if a.command == 'list':
        for c in data['cases']:
            here = all((SCANS / c['folder'] / f).is_file() for s in c['slots'] for f in s['files'])
            rec = c.get('recorded') or {}
            print(f"{c['name']:<22} {c.get('tier', 'quick'):<6} {len(c['slots'])} parts  scans {'here' if here else 'MISSING'}  "
                  f"recorded {rec.get('version', '-')} {rec.get('date', '')}  {'approved' if c.get('approved') else 'not yet approved'}")
        return
    if a.command == 'record' and not a.names:
        sys.exit('record: name the releases (so nothing is recorded by accident)')
    chosen = [cases[n] for n in a.names] if a.names else [c for c in data['cases'] if a.large or c.get('tier', 'quick') != 'large']
    chosen = require_cases(chosen, SCANS, a.names, lambda s: not a.covers or s['part'] not in DISC_PARTS)
    bad = 0
    for c in chosen:
        t0 = time.time(); print(f"== {c['name']}", flush=True)
        got = make(c, a.keep, a.covers)
        if isinstance(got, str) or not got:
            print('   FAILED:', got or 'no results', flush=True)
            bad += 1
            continue
        if a.command == 'record':
            if a.covers:                                   # replace only sleeves and sheets; records and CDs stay
                c['expect'] = [e for e in c.get('expect', []) if e['part'] in DISC_PARTS] + list(got.values())
            else:
                c['expect'] = list(got.values())
            c['approved'] = bool(a.approved)
            c['recorded'] = {'version': version(), 'date': datetime.date.today().isoformat()}
            for g in got.values():
                print(f"   recorded {g['part']:<8} {g['verdict']:<8} {g['size_mm']} upright {g['rotate']}" + (f"  | {'; '.join(g['why'])[:110]}" if g['why'] else ''))
        else:
            want = {key(e['part'], e['files']): e for e in c.get('expect', [])}
            if not want:
                print('   nothing recorded yet for this release (use: record)'); bad += 1; continue
            if a.covers:
                want = {k: v for k, v in want.items() if v['part'] not in DISC_PARTS}
            for k in sorted(set(want) | set(got)):
                if k not in got:
                    print(f"   DIFFERENT {want[k]['part']}: not made any more"); bad += 1
                elif k not in want:
                    print(f"   DIFFERENT {got[k]['part']}: made, but not in the reference"); bad += 1
                else:
                    diff = compare(want[k], got[k])
                    print(f"   {'DIFFERENT' if diff else 'same     '} {got[k]['part']:<8} {got[k]['verdict']:<8} {got[k]['size_mm']}" + ('  | ' + '; '.join(diff) if diff else '')
                          + (f"  | WHY {'; '.join(got[k]['why'])[:240]}" if got[k]['verdict'] != 'GOOD' and got[k].get('why') and not any(d_.startswith('verdict') for d_ in diff) else ''))
                    bad += bool(diff)
        print(f'   ({time.time() - t0:.0f} s)', flush=True)
    if a.command == 'record' and not bad:
        REF.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
    if a.command == 'run':
        print(f"Reference: {'ALL THE SAME' if not bad else str(bad) + ' FAILED OR DIFFERENT'}")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
