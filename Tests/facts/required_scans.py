"""Fail before processing when a requested reference set is incomplete."""
from pathlib import Path


def require_cases(cases, root, names=(), include=lambda slot: True):
    unknown = set(names) - {case['name'] for case in cases}
    if unknown:
        raise SystemExit('Unknown release: ' + ', '.join(sorted(unknown)))
    selected, errors = [], []
    for case in cases:
        if names and case['name'] not in names:
            continue
        slots = [slot for slot in case['slots'] if include(slot)]
        if not slots:
            if names or not case['slots']:
                errors.append(f"{case['name']}: no applicable parts")
            continue
        selected.append(case)
        for slot in slots:
            if not slot['files']:
                errors.append(f"{case['name']}: no files for {slot['part']}")
            for name in slot['files']:
                path = Path(root) / case['folder'] / name
                if not path.is_file() or not path.stat().st_size:
                    errors.append(f"{case['name']}: missing or empty scan {path}")
    if errors or not selected:
        raise SystemExit('Incomplete test. No scans processed.\n' + '\n'.join(errors or ['No applicable parts.']))
    return selected
