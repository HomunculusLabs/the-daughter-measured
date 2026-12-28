"""Mechanical deliverable checks only, not the campaign's independent review."""
from pathlib import Path
import json, re, hashlib
folder=Path.cwd()
assert folder.name=='20261227-burn-D144'
body=Path('brief.md').read_text(); index=Path('index_line.txt').read_text(); out=Path('output.txt').read_text()
assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D144')
assert re.findall('^## (.*)$',body,re.M)==['Verified','What it means','Open questions']
assert len(index.splitlines())==1
for name in ['PREREG.md','analyze.py','overlap.py','ADDENDUM.md','freeze.json','natural.tsv.gz','forced.tsv.gz','prefixes.tsv']:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in out, name
for name in ('brief.md','index_line.txt'):
    s=Path(name).read_text()
    tokens=re.findall(r'\d+(?:\.\d+)?',s)
    missing=set(t for t in tokens if not re.search(r'(?<![\d.])'+re.escape(t)+r'(?!\d|\.\d)',out))
    print(name,'numbers',len(tokens),'not found with numeric boundaries',sorted(missing))
    assert all(t in out for t in tokens)
assert 'RECOUNT PASS' in out and 'VERDICT D144 SUPPORTED 4/4' in out
assert len(json.loads(Path('followups.json').read_text()))<=2
print('Files and numeric strings PASS')
