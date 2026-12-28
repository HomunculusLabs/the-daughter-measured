"""Receipt integrity and deliverable schema. Run via dpy after roundoff.py."""
import hashlib,json,re
from pathlib import Path
output=Path('output.txt'); log=output.read_text()
assert all(tag in log for tag in ['REPLAY PASS','RECEIPT PASS','Source-order checks PASS','VERDICT D189 output-final erasure PARTIAL/UNRESOLVED'])
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict']=='PASS' and isinstance(v['notes'],str) and len(v['notes'])
for f in Path('../20261227-burn-D189').iterdir():
    if f.is_file():assert str(f)+' '+hashlib.sha256(f.read_bytes()).hexdigest() in log
limit=re.search(r'absolute tolerance (\S+) on logits',Path('PREREG.md').read_text()).group(1)
for name in ['four-block sum vs direct log odds','direct deletion vs subtraction']:
    assert float(re.search('max absolute error '+name+r' (\S+)',log).group(1))<float(limit)
confirm='Both independent maximum errors below preregistered absolute tolerance '+limit+' on logits.'
for fname in ['AUDIT.md','VERDICT.json']:
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',Path(fname).read_text())
    missing=[s for s in nums if s not in log and s not in confirm]
    assert not missing,missing
    print(fname,'numerical receipts OK')
print(confirm,v['verdict'])
if confirm not in log:
    with output.open('a') as f:print(confirm,'VERDICT.json schema, receipts and source integrity PASS',file=f,sep='\n')
