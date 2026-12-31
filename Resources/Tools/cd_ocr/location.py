"""One local text worker for all packaged jobs, including word boxes."""
import os
from pathlib import Path
import shutil

RESOURCES = Path(__file__).resolve().parents[2]
# Detect the resource tree even if a user renames the application.
PACKAGED = (RESOURCES.parent.name == 'Contents' and RESOURCES.name == 'Resources')
RUNTIME = (RESOURCES/'TextRuntime' if PACKAGED else
           Path(os.environ.get('SLEEVE_CD_OCR_DIR') or
                Path.home()/'Library/Application Support/com.repriselabs.Sleeve/OCR-CD'))


def initialize():
    if PACKAGED:
        for key in ('NODE_OPTIONS', 'NODE_PATH', 'NODE_COMPILE_CACHE', 'NODE_REPL_EXTERNAL_MODULE',
                    'NODE_EXTRA_CA_CERTS', 'NODE_V8_COVERAGE', 'NODE_ICU_DATA'):
            os.environ.pop(key, None)
        os.environ['SLEEVE_CD_OCR_DIR'] = str(RUNTIME)
        if not available():
            raise RuntimeError('The built-in text reader is incomplete. Reinstall Sleeve from the full download.')


def available():
    return (os.access(RUNTIME/'node', os.X_OK) and (RUNTIME/'vision-compatible.cjs').is_file()
            and (RUNTIME/'node_modules/tesseract.js/package.json').is_file()
            and (RUNTIME/'node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz').is_file()
            and (not PACKAGED or os.access(RUNTIME/'tesseract', os.X_OK)))


def word_reader():
    if PACKAGED:
        return str(RUNTIME/'tesseract')
    # Development without a built application.
    return shutil.which('tesseract') or next((p for p in
        ('/opt/homebrew/bin/tesseract', '/usr/local/bin/tesseract') if os.access(p, os.X_OK)), None)
