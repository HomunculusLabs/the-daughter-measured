"""Delivery checks; no new ratings. dpy verify.py from the run directory."""
import re,hashlib,json,sys
sys.dont_write_bytecode=True
from pathlib import Path

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
o=Path('output.txt').read_text();b=Path('brief.md').read_text();idx=Path('index_line.txt').read_text()
assert o==Path('primary.txt').read_text()+'\n'+Path('supplement.txt').read_text()
assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert [r for r in b.splitlines() if r.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert len(idx.splitlines())==1 and len(idx)>10
assert len(json.loads(Path('followups.json').read_text()))<=2
checks=[]
for f in ('brief.md','index_line.txt'):
    text=Path(f).read_text()
    numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',text)
    missing=[v for v in numbers if v not in o]
    print(f,len(numbers),'tokens, missing',missing);assert not missing
    for u in re.findall('「([^」]+)」',text):assert u in o,u
    print(f,'numbers:',', '.join(dict.fromkeys(numbers)))
for f in ['PREREG.md','ADDENDUM.md','analyze.py','contrasts.py','prep.py','sheets.py','seal.py','primary.txt','supplement.py','duals.py','panel.json','items.tsv','matches.tsv','dual.json','dual-items.tsv','dual-controls.tsv','dual-matches.tsv','poem.txt']:
    assert sha(f) in o, f
for name in ['dual.sha256','sheets.sha256','fern.lock','reed.lock','birch.lock','ash.lock','larch.lock','willow.lock']:
    assert sha(name) in o,name
    for line in Path(name).read_text().splitlines():
        digest,path=line.split();assert digest==sha(path),path;checks.append(path)
assert sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('Verified page/answer files:',len(checks),'unique',len(set(checks)),'weights hash PASS')
for f in ['brief.md','output.txt','index_line.txt','PREREG.md','analyze.py']:print(f,sha(f))
print('PASS delivery integrity, not independent scientific verification')
