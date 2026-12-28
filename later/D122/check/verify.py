"""Consumer-side schema and receipt check after the D122-v decision."""
from pathlib import Path
import hashlib,json,re
report=Path('output.txt').read_text()
verdict=json.loads(Path('VERDICT.json').read_text())
assert set(verdict)=={'verdict','notes'} and verdict['verdict'] in {'PASS','FIX','FAIL'} and verdict['notes'].strip()
for name in ['AUDIT.md','VERDICT.json']:
    tokens=re.findall(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+|%)?',Path(name).read_text())
    missing=[v for v in tokens if v not in report];assert not missing, (name,missing)
    print(name,'all numeric strings receipted')
for path in [Path('analyze.py'),Path('audit.py'),Path('PREREG.md'),Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'),*Path('../20261227-burn-D122').iterdir()]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() in report, path
assert 'Independent gates [False, False, True, False, False] => D122 PARTIALLY SUPPORTED 1/5' in report and '6@21 13@24' in report
print('Schema, run fingerprints and ledger PASS:',verdict['verdict'])
