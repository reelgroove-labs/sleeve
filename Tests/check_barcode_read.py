"""A failed barcode read is not the same as 'no barcode' (0.5.53). One scan returned nothing in one run and read its
barcode in 2.8 s later. So: try once more, and if that fails too, give the reason."""
import os, sys, subprocess, json, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Resources', 'Tools'))
import scan_vakken as V
calls = []
def fake(results):
    it = iter(results)
    def run(cmd, **kw):
        calls.append(cmd); r = next(it)
        if isinstance(r, BaseException):
            raise r
        return types.SimpleNamespace(returncode=r[0], stdout=r[1], stderr=r[2])
    return run
ok = (0, json.dumps({'barcodes': ['0602445294169']}), '')
# 1. first read hangs, second one works: barcode found, no problem reported
V.subprocess.run = fake([subprocess.TimeoutExpired('ocr', 120), ok])
assert V.barcodes('/x/0009.tif') == ['0602445294169'] and '/x/0009.tif' not in V.BARCODE_PROBLEMS
# 2. too slow twice: empty, with the reason
V.subprocess.run = fake([subprocess.TimeoutExpired('ocr', 120)] * 2)
assert V.barcodes('/x/0009.tif') == [] and 'longer than 120 s' in V.BARCODE_PROBLEMS['/x/0009.tif']
# 3. error in text recognition: the error line becomes the reason
V.subprocess.run = fake([(1, '', 'Error: file not readable'), (1, '', 'Error: file not readable')])
assert V.barcodes('/x/0008.tif') == [] and 'file not readable' in V.BARCODE_PROBLEMS['/x/0008.tif']
# 4. read, but no barcode on the scan: empty and NOT a problem
V.subprocess.run = fake([(0, json.dumps({'barcodes': []}), '')])
assert V.barcodes('/x/0007.tif') == [] and '/x/0007.tif' not in V.BARCODE_PROBLEMS
print('barcode: once more after a failed read; if it keeps failing, the reason; no barcode is not an error')
