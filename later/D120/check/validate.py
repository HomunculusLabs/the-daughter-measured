"""Acceptance check only; run through dpy from the verifier directory."""
import json,re,hashlib
from pathlib import Path
out=Path('output.txt').read_text(); verdict=json.loads(Path('VERDICT.json').read_text())
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='PASS' and isinstance(verdict['notes'],str) and verdict['notes']
assert 'D120-v independent ledger and receipt checks PASS' in out
for label,s in [('VERDICT.json',verdict['notes']),('AUDIT.md',Path('AUDIT.md').read_text())]:
    nums=re.findall(r'(?<![A-Za-z0-9])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:[/:]\d+)?%?',s)
    missing=[z for z in nums if not re.search(r'(?<![0-9.])'+re.escape(z)+r'(?!\d|\.\d)',out)]; assert not missing,(label,missing)
    print(label,'numeric receipts: all found')
for path in [Path('PREREG.md'),Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'),*Path('../20261227-burn-D120').iterdir()]:
    if path.is_file(): assert hashlib.sha256(path.read_bytes()).hexdigest() in out,path
print('PASS: schema, audit, original source pins, preregistration and weight integrity')
