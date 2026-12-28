"""Verify the D176-v delivery format and numerical citations, no model use."""
from pathlib import Path
import json, re, hashlib
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict'] in {'PASS','FIX','FAIL'} and isinstance(v['notes'],str) and v['notes']
out=Path('output.txt').read_text()
assert 'D176-v verification complete' in out and 'Rechecked original artifact digests unchanged.' in out
for f in ['VERDICT.json','AUDIT.md']:
    absent=[token for token in re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',Path(f).read_text()) if token not in out]
    print(f,'missing receipts:',absent);assert not absent
for f in Path('../20261227-burn-D176').iterdir():assert hashlib.sha256(f.read_bytes()).hexdigest() in out
print('Schema and numeric receipts pass; original artifacts unchanged.')
