#!/usr/bin/env python3
"""Cd-indeling meten tegen het antwoordblad (Tests/fixtures/cd_antwoordblad.json).

Per release: Sleeve deelt in (suggestGroups, zoals de app) en verwerkt de benoemde vakken (scan). Per scan:
  GOED-NAAM  Sleeve gaf de naam van het antwoordblad
  TWIJFEL    Sleeve gaf geen naam (unknown) - mag, Sleeve vraagt het dan
  FOUT-NAAM  Sleeve gaf een andere naam - mag nooit
Plus het oordeel van de verwerking (GOED/TWIJFEL/FOUT/niet gemaakt) ter informatie.
Exit 1 bij een FOUT-NAAM. Gebruik: cd_antwoorden.py [--uit MAP] [release-naam ...]
(Claude, 29 nov 2026; plan docs/superpowers/plans/2026-11-29-cd-indeling.md, taak 1.)
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BR = ROOT / 'Resources' / 'studio_bridge.py'
FIX = ROOT / 'Tests' / 'fixtures' / 'cd_antwoordblad.json'
ENV = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='1')
ENV.pop('SLEEVE_LICHTKOLOM', None)
_TOKEN = os.path.expanduser('~/Library/Application Support/com.repriselabs.Sleeve/discogs-token')
if os.path.exists(_TOKEN) and not ENV.get('SLEEVE_DISCOGS_TOKEN'):          # zoals de app (Sleeve 0.5.64): Discogs eist een token
    ENV['SLEEVE_DISCOGS_TOKEN'] = open(_TOKEN).read().strip()


def events(log):
    for line in Path(log).read_text().splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            pass


def bridge(req, d, name):
    (d / f'{name}.json').write_text(json.dumps(req, indent=1))
    with open(d / f'{name}.log', 'w') as log:
        subprocess.run([sys.executable, str(BR), str(d / f'{name}.json')], stdout=log, stderr=subprocess.STDOUT, env=ENV)
    return list(events(d / f'{name}.log'))


def run(rel, out):
    d = out / rel['release'].replace(' ', '_'); (d / 'output').mkdir(parents=True, exist_ok=True)
    files = list(rel['files'])
    ev = bridge({'action': 'suggestGroups', 'inputs': [{'path': f, 'reference': False} for f in files], 'format': 'cd',
                 'discogs': rel['discogs'], 'slots': [], 'output': str(d / 'output')}, d, 'groups')
    groups = next((e['groups'] for e in ev if e.get('event') == 'groups'), [])
    part_of = {f: g['part'] for g in groups for f in g['files']}
    errors = [e.get('message') for e in ev if e.get('event') == 'error']
    inputs = [{'group': f'saved-{i}', 'path': f, 'partial': False, 'part': g['part'], 'source': '', 'reference': False}
              for i, g in enumerate(groups) if g['part'] != 'unknown' for f in g['files']]
    verdict = {}
    if inputs:
        ev2 = bridge({'action': 'scan', 'inputs': inputs, 'discogs': rel['discogs'], 'variant': '', 'useNames': True,
                      'useStand': True, 'useColour': False, 'strength': 1, 'scope': 'vinyl', 'format': 'cd', 'year': '',
                      'packaging': 'auto', 'output': str(d / 'output')}, d, 'scan')
        for e in ev2:
            if e.get('event') == 'outputs':
                for f in e.get('files', []):
                    verdict[f.get('part')] = f.get('verdict')
    rows = []
    for f, want in rel['files'].items():
        got = part_of.get(f, 'unknown')
        mark = 'GOED-NAAM' if got == want else ('TWIJFEL' if got == 'unknown' else 'FOUT-NAAM')
        rows.append((os.path.basename(f), want, got, mark, verdict.get(got, '-') if got != 'unknown' else '-'))
    return rows, errors


def main():
    args = sys.argv[1:]
    out = Path(args[args.index('--uit') + 1]) if '--uit' in args else ROOT.parent.parent / 'onderzoek' / f"cd-antwoorden-{time.strftime('%Y%m%d-%H%M')}"
    names = [a for i, a in enumerate(args) if a != '--uit' and (i == 0 or args[i - 1] != '--uit')]
    rels = [r for r in json.load(open(FIX)) if not names or r['release'] in names]
    out.mkdir(parents=True, exist_ok=True)
    tally, report = {'GOED-NAAM': 0, 'TWIJFEL': 0, 'FOUT-NAAM': 0}, []
    for rel in rels:
        rows, errors = run(rel, out)
        report.append(f"== {rel['release']}" + (f"  FOUT: {errors}" if errors else ''))
        for name, want, got, mark, v in rows:
            tally[mark] += 1
            report.append(f"   {mark:9} {name:48} wil {want:11} kreeg {got:11} verwerking {v}")
        print('\n'.join(report[-len(rows) - 1:]), flush=True)
    summary = f"\nTOTAAL: {tally['GOED-NAAM']} goed, {tally['TWIJFEL']} twijfel, {tally['FOUT-NAAM']} fout ({out})"
    print(summary)
    (out / 'Antwoorden.txt').write_text('\n'.join(report) + summary + '\n')
    sys.exit(1 if tally['FOUT-NAAM'] else 0)


if __name__ == '__main__':
    main()
