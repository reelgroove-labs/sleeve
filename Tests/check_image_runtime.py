"""Neither a legacy CD interpreter nor a Mac-specific user site should affect a worker."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'Resources'))
import studio_bridge as bridge

class Capture(Exception):
    pass

with tempfile.TemporaryDirectory(prefix='runtime test ') as folder:
    home = Path(folder).resolve()
    for name in ('Runtime-CD', 'Runtime'):
        old = home/'Library/Application Support/com.repriselabs.Sleeve'/name/'bin/python3'
        old.parent.mkdir(parents=True)
        old.symlink_to('/usr/bin/false')
    for fmt, part, route in [('cd', 'cd', 'scan_cd_route.py'), ('cd-cardsleeve','back','scan_cd_route.py'),
                             ('vinyl', 'labelb', 'scan_facts_route.py')]:
        with patch.object(Path, 'home', return_value=home), patch.object(bridge.subprocess, 'Popen', side_effect=Capture) as popen:
            try:
                bridge.facts_part({'format':fmt}, part, ['scan.tif'], home, home, fmt=fmt)
            except Capture:
                pass
            popen.assert_called_once()
            cmd = popen.call_args.args[0]
            assert Path(cmd[1]).name == route and cmd[0] == sys.executable, cmd
            assert popen.call_args.kwargs['env']['SLEEVE_IMAGE_PYTHON'] == sys.executable
    # Exercise the actual dispatch script with a fake, obsolete Runtime-CD installed.
    tools = home/'Contents/Resources/Tools'
    (tools/'cd_ocr').mkdir(parents=True)
    (tools/'cd_ocr/recognize.py').write_text('import sys, cv2; print(cv2.__version__, sys.executable)')
    shutil.copyfile(root/'Resources/Tools/cd_ocr/dispatch', tools/'sleeve_ocr')
    bundled = tools.parent/'ImageRuntime/bin/python3.11'
    bundled.parent.mkdir(parents=True)
    bundled.symlink_to(sys.executable)
    env = dict(os.environ, HOME=folder, SLEEVE_CD_TESSERACT='1', SLEEVE_IMAGE_PYTHON='/usr/bin/false')
    output = subprocess.check_output(['/bin/zsh', str(tools/'sleeve_ocr'), 'scan.png'], text=True, env=env)
    assert output.strip() == f'4.12.0 {bundled}', output
print('Image runtime: CD, card, vinyl and OCR ignore legacy installations.')

# A fresh Mac and a Mac with a separate OCR-CD installation must select the
# exact same reader. Never silently change orientation rules if it is missing.
import importlib.util
with tempfile.TemporaryDirectory(prefix='Offline reader ') as temp:
    resources = Path(temp).resolve()/'Renamed.APP/Contents/Resources'
    module = resources/'Tools/cd_ocr/location.py'
    module.parent.mkdir(parents=True)
    shutil.copyfile(root/'Resources/Tools/cd_ocr/location.py', module)
    runtime = resources/'TextRuntime'
    with patch.dict(os.environ, {'SLEEVE_CD_OCR_DIR':temp, 'NODE_OPTIONS':'--invalid',
                                 'NODE_PATH':temp, 'HOME':temp}), patch('shutil.which', return_value='/usr/bin/false'):
        spec = importlib.util.spec_from_file_location('offline_location', module)
        location = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(location)
        assert location.PACKAGED and location.RUNTIME == runtime
        assert location.word_reader() == str(runtime/'tesseract')
        try:
            location.initialize()
        except RuntimeError as err:
            assert 'incomplete' in str(err)
        else:
            raise AssertionError('Missing OCR worker silently accepted')
        for component in ['node','vision-compatible.cjs','tesseract','node_modules/tesseract.js/package.json',
                          'node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz']:
            path = runtime/component
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o755)
        location.initialize()
        assert os.environ.get('SLEEVE_CD_OCR_DIR') == str(runtime)
        assert not os.environ.get('NODE_OPTIONS') and not os.environ.get('NODE_PATH')
print('Text runtime: fresh, obsolete and missing reader installations checked.')
