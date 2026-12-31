"""One OCR allowance per label during arrangement, or per output during Process."""
import contextvars
import functools
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

TOTAL = 45.
VISION_LIMIT = 8.
RESERVE = 15.
_active = contextvars.ContextVar('label_reader', default=None)
_sources = {}
_failed = {mode: threading.Event() for mode in ('accurate', 'fast')}


class Reader:
    def __init__(self, directory=None):
        self.directory = directory
        self.end = None
        self.offline = False
        self.exhausted = False
        self.failed = False
        self.before_local = None

    def flag(self, name):
        return self.directory / ('ocr-' + name)

    def mark(self, name):
        if self.directory:
            self.flag(name).touch()

    def remaining(self):
        # The part worker and its orientation subprocess run sequentially.
        # Both load the same deadline. No budget is spent while stitching.
        if self.end is None:
            self.end = time.monotonic() + TOTAL
            if self.directory:
                stamp = self.flag('end')
                try:
                    with stamp.open('x') as out:
                        out.write(str(self.end))
                except FileExistsError:
                    self.end = float(stamp.read_text())
        return max(0., self.end - time.monotonic())

    def unavailable(self):
        if self.directory and self.end is None and self.flag('failed').exists():
            self.failed = True
        if self.exhausted or self.failed:
            return True
        if self.end is not None and not self.remaining():
            self.expire()
            return True
        return False

    def expire(self):
        if not self.exhausted:
            self.exhausted = True
            self.mark('expired')
            print('SLEEVE_STEP label reading time used up, checking available evidence', file=sys.stderr, flush=True)

    def read(self, executable, args, timeout, *, independent=False):
        if self.unavailable():
            return ''
        remaining = self.remaining()
        # Accurate Vision can stall while fast Vision remains responsive.
        # Share only accurate failures across parts. Retry fast on each new output.
        if not independent:
            mode = 'accurate' if '--boxes' in args else 'fast'
            blocked = None
            if self.directory:
                root = self.directory.parent if mode == 'accurate' else self.directory
                blocked = root / ('vinyl-vision-' + mode + '-timeout')
            self.offline = (blocked.exists() if blocked else _failed[mode].is_set()) or remaining <= RESERVE
            if not self.offline:
                try:
                    result = subprocess.run([executable, *args], capture_output=True, text=True,
                                            timeout=min(timeout, VISION_LIMIT, remaining-RESERVE), check=True)
                    return result.stdout
                except (OSError, subprocess.SubprocessError) as error:
                    self.offline = True
                    if blocked:
                        blocked.touch()
                    else:
                        _failed[mode].set()
                    print(f'SLEEVE_STEP {mode} Vision unavailable ({type(error).__name__})', file=sys.stderr, flush=True)
            self.mark('fallback')
            print(f'SLEEVE_STEP switching to local Tesseract for {mode} reading', file=sys.stderr, flush=True)
            if self.before_local is not None:
                # Only a stitched vinyl booklet installs this one-shot probe.
                probe, self.before_local = self.before_local, None
                probe()
        if self.remaining() <= 0:
            self.expire()
            return ''
        try:
            from cd_ocr.recognize import recognize
            out = recognize(args[0], len(args)>1, deadline=self.end)
            if out is None:
                raise ValueError('no OCR response')
            if not independent:
                self.mark('used-local')
            return out
        except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            if self.remaining() <= 0:
                self.expire()
            elif not independent or self.offline:
                self.failed = True
                self.mark('failed')
                print(f'SLEEVE_STEP local label reader unavailable ({error})', file=sys.stderr, flush=True)
            return ''


_work = os.environ.get('SLEEVE_VINYL_READ_DIR')
_worker = Reader(Path(_work)) if _work else None


def current():
    return _active.get() or _worker


def for_scan(fn):
    """Reuse the same allowance on rechecks of one input, including nested reads."""
    @functools.wraps(fn)
    def wrapped(path, *args, **kwargs):
        if current() is not None:
            return fn(path, *args, **kwargs)
        reader = _sources.setdefault(os.path.realpath(path), Reader())
        token = _active.set(reader)
        try:
            return fn(path, *args, **kwargs)
        finally:
            _active.reset(token)
    return wrapped
