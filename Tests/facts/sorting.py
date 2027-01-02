#!/usr/bin/env python3
"""Test for automatic arranging (scan_slots.py): does every scan of the releases in reference.json land in the right
slot? Nothing is processed, so this takes minutes.

sorting.py [name ...]

Exit 0 for an exact match, 1 for failed or missing input/output, 2 for groups needing review.

Per release GOOD (good: every stack is exactly one slot with the right name), or what is wrong:
FAILED (wrong): scans of different parts in one stack, or a stack with a wrong name
SPLIT (split): one part in several stacks (no wrong slot, only extra dragging)
NAMELESS (nameless): the stack is right but has no name (you choose the part)"""
import json, os, subprocess, sys
from pathlib import Path
from required_scans import require_cases
ROOT = Path(__file__).resolve().parents[2]
REF = json.load(open(Path(__file__).with_name('reference.json')))
SCANS = Path(os.environ.get('SLEEVE_TESTSCANS') or Path.home() / 'Desktop')
only = set(sys.argv[1:])
total = {'GOOD': 0}; bad = 0
for c in require_cases(REF['cases'], SCANS, only):
    folder = SCANS / c['folder']
    truth = {str(folder / f): (i, s['part']) for i, s in enumerate(c['slots']) for f in s['files']}
    r = subprocess.run([sys.executable, str(ROOT / 'Resources/Tools/scan_slots.py'),
                        c.get('discogs', ''), c.get('format', ''), '', *truth], capture_output=True, text=True)
    try:
        groups = json.loads(r.stdout.strip().splitlines()[-1])['groups']
        if r.returncode or not groups or any(not g['files'] or not g.get('part') for g in groups):
            raise ValueError('incomplete grouping')
    except (ValueError, IndexError, KeyError, TypeError):
        print(f"{c['name']:26s} FAILED: no result ({(r.stderr or '').strip().splitlines()[-1:]})")
        total['FAILED'] = total.get('FAILED', 0) + 1
        bad += 1
        continue
    notes = []; verdict = 'GOOD'
    placed = {f for g in groups for f in g['files']}
    if placed != set(truth) or sum(len(g['files']) for g in groups) != len(truth):
        notes.append(f'{len(set(truth) - placed)} scans in no stack'); verdict = 'FAILED'
    per_slot = {}
    for g in groups:
        slots = {truth[f][0] for f in g['files'] if f in truth}
        want = {truth[f][1] for f in g['files'] if f in truth}
        if not want:
            verdict = 'FAILED'
            notes.append('unknown source in group')
            continue
        if len(slots) > 1:
            verdict = 'FAILED'; notes.append('together: ' + '+'.join(sorted(want)))
        elif g['part'] == 'unknown':
            if verdict == 'GOOD': verdict = 'NAMELESS'
            notes.append(f'nameless: {want.pop()}')
        elif g['part'] not in want:
            verdict = 'FAILED'; notes.append(f"{g['part']} should be {want.pop()}")
        for sl in slots:
            per_slot[sl] = per_slot.get(sl, 0) + 1
    split = [c['slots'][sl]['part'] for sl, n in per_slot.items() if n > 1]
    if split:
        notes.append('split: ' + ', '.join(split))
        if verdict in ('GOOD', 'NAMELESS'): verdict = 'SPLIT'
    total[verdict] = total.get(verdict, 0) + 1; bad += verdict == 'FAILED'
    print(f"{c['name']:26s} {verdict:9s} {'; '.join(notes)}", flush=True)
print('Total:', ', '.join(f'{k} {v}' for k, v in total.items()))
if bad or not sum(total.values()):
    sys.exit(1)
if total.get('NAMELESS') or total.get('SPLIT'):
    sys.exit(2)
