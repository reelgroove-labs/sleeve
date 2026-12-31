"""Keep finished scan components before release-wide finishing can change them."""
import hashlib
import copy
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

FOLDER = '.sleeve-resume'
RECIPE_KEYS = ('discogs', 'variant', 'useNames', 'format', 'year', 'packaging', 'labelExpandMM',
               'seamLevel', 'levelVinyl', 'windowDetail')
ENV_KEYS = ('SLEEVE_APP_VERSION', 'SLEEVE_LIGHT_COLUMNS', 'SLEEVE_NAME_TEMPLATE', 'SLEEVE_CD_STACK_RING')


def signature(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def optional_signature(path):
    if path:
        try:
            return signature(path)
        except FileNotFoundError:
            pass
    return None


def recipe(req, jobs):
    from scan_legacy import find
    from scan_window_detail import remembered_detail

    folders = {Path(path).parent for _, paths in jobs for path in paths}
    decisions = {str(folder): optional_signature(find(folder / '.sleeve-decisions.json'))
                 for folder in folders}
    details = [req.get('windowDetail') or remembered_detail(paths) for part, paths in jobs if part == 'front']
    photos = {key: [path, optional_signature(path)] for key in ('processCover', 'processDisc')
              if (path := req.get(key))}
    return {'settings': {key: req.get(key) for key in RECIPE_KEYS},
            **({'processPhotos': photos} if photos else {}),
            'environment': {key: os.environ.get(key) for key in ENV_KEYS},
            'decisions': decisions,
            'windowDetails': [[str(path), optional_signature(path)] for path in details if path],
            'lightProfile': optional_signature(os.environ.get('SLEEVE_LIGHT_COLUMNS')),
            'jobs': [{'part': part, 'scans': [[path, signature(path)] for path in paths]}
                     for part, paths in jobs]}


def copy_file(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == 'darwin':
        clone = ctypes.CDLL(None, use_errno=True).clonefile
        clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        if clone(os.fsencode(source), os.fsencode(destination), 0) == 0:
            return
    shutil.copy2(source, destination)


def copy_artifact(source, destination):
    if source.is_dir():
        shutil.copytree(source, destination, copy_function=copy_file, dirs_exist_ok=True)
    else:
        copy_file(source, destination)


def artifacts(result):
    fields = [result, *result.get('panels', [])]
    for row in fields:
        for key in ('path', 'seamDetails'):
            if row.get(key):
                yield row, key


def contained(root, path):
    return Path(path).resolve().relative_to(root.resolve())


def booklet_proof(record, folder):
    """Bind every saved vinyl page to its PNG and all original tiles."""
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())
    for name in [folder / record['path'], *record['scans']]:
        with open(name, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


class ScanCheckpoint:
    def __init__(self, output, settings):
        self.output = output
        self.folder = output / FOLDER
        self.settings = settings
        self.verified_pages = set()

    def booklet_page(self, result):
        return (result.get('part') == 'insert' and result.get('path')
                and (self.settings['settings'].get('format') == 'vinyl' or result.get('booklet_source_frames')))

    def checked_booklet(self, result):
        review = result.get('paper_border_audit') or {}
        return (self.booklet_page(result) and review.get('status') == 'verified' and not review.get('unmeasured')
                and not any(not f.get('within_tolerance') for f in review.get('findings', []))
                and not result.get('booklet_stitch_work'))

    def save(self, index, result):
        if result.get('verdict') not in ('GOOD', 'DOUBT') or not (result.get('path') or result.get('panels')):
            return
        if not self.folder.exists():
            self.folder.mkdir()
            (self.folder / 'recipe.json').write_text(json.dumps(self.settings), encoding='utf-8')
        ready = self.folder / str(index)
        if ready.exists():
            return
        part = Path(tempfile.mkdtemp(dir=self.folder, prefix='.saving-'))
        try:
            record = copy.deepcopy(result)
            fingerprints = {}
            saved = set()
            for row, key in artifacts(record):
                source = Path(row[key])
                relative = contained(self.output, source)
                if relative not in saved:
                    copy_artifact(source, part / relative)
                    saved.add(relative)
                row[key] = str(relative)
                if key == 'path':
                    fingerprints[str(relative)] = signature(part / relative)
            entry = {'result': record, 'files': fingerprints}
            if self.booklet_page(record):
                entry['booklet_proof'] = booklet_proof(record, part)
            (part / 'result.json').write_text(json.dumps(entry), encoding='utf-8')
            part.replace(ready)
        finally:
            if part.exists():
                shutil.rmtree(part, ignore_errors=True)

    def recover(self, previous, jobs, log=lambda message: None):
        self.verified_pages.clear()
        previous = Path(previous).resolve()
        if previous.parent != self.output.parent.resolve():
            return {}
        saved = previous / FOLDER
        try:
            if json.loads((saved / 'recipe.json').read_text(encoding='utf-8')) != self.settings:
                return {}
        except (OSError, ValueError):
            return {}
        reused = {}
        for index, (part, scans) in enumerate(jobs):
            source = saved / str(index)
            try:
                entry = json.loads((source / 'result.json').read_text(encoding='utf-8'))
                result = entry['result']
                if (result.get('part') != part or sorted(result.get('scans') or []) != sorted(scans)
                        or result.get('verdict') not in ('GOOD', 'DOUBT')):
                    continue
                if not result.get('path') and not result.get('panels'):
                    continue
                # An incomplete OCR pass is retryable even if the border evidence is sound.
                if (part == 'insert' and result.get('ocr_incomplete') and result.get('verdict') == 'DOUBT'
                        and (result.get('upright') or {}).get('verdict') == 'DOUBT'
                        and (self.settings['settings'].get('format') == 'vinyl' or result.get('booklet_source_frames'))):
                    continue
                copied = []
                for row, key in artifacts(result):
                    relative = Path(row[key])
                    contained(source, source / relative)
                    original = source / relative
                    target = self.output / relative
                    contained(self.output, target)
                    if key == 'path' and signature(original) != entry['files'][str(relative)]:
                        raise ValueError('Checkpoint image changed')
                    if not original.exists() or target.exists():
                        raise ValueError('Checkpoint artifact missing or colliding')
                    copied.append((row, key, original, target, relative))
                if 'booklet_proof' in entry or self.booklet_page(result):
                    if not self.booklet_page(result) or entry.get('booklet_proof') != booklet_proof(result, source):
                        continue
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            moved = []
            try:
                # Read everything before moving any output into the new run.
                with tempfile.TemporaryDirectory(dir=self.output, prefix='.recovering-') as scratch:
                    staged = Path(scratch)
                    # The group path can also be the first panel's path.
                    unique = {relative: (original, target) for _, _, original, target, relative in copied}
                    for relative, (original, _) in unique.items():
                        copy_artifact(original, staged / relative)
                    for relative, (_, target) in unique.items():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        (staged / relative).rename(target)
                        moved.append(target)
                    for row, key, _, target, _ in copied:
                        row[key] = str(target)
            except OSError as error:
                for target in reversed(moved):
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                log(f'{part}: saved result could not be copied; processing it again: {error}')
                continue
            try:
                self.save(index, result)
            except (OSError, ValueError) as error:
                log(f'{part}: reused the saved result, but could not save a new checkpoint: {error}')
            reused[index] = result
            if self.checked_booklet(result):
                self.verified_pages.add(index)
        return reused
