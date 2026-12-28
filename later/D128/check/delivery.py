"""Validate this run's receipts and deliverable format, not a scientific review."""
from pathlib import Path
import re, hashlib,json
s=Path('output.txt').read_text()
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict'] in ('PASS','FIX','FAIL') and isinstance(v['notes'],str) and v['notes']
for f in ['PREREG.md','audit.py','replay.py']:
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in s
for f in ['AUDIT.md','VERDICT.json']:
    missed={n for n in re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',Path(f).read_text()) if n not in s}
    print(f,'missing numbers:',sorted(missed));assert not missed
assert s.endswith('D128-v COMPUTATIONAL AUDIT PASS\n')
for p in Path('../20261227-burn-D128').iterdir():
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() in s
print('Delivery valid:',v['verdict'],'; all source files still match the audit receipts.')
