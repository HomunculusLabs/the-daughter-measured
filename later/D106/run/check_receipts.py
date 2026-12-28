"""Mechanical receipt and artifact checks only; not an independent review."""
from pathlib import Path
from hashlib import sha256
import re
import json
import math

out=Path('output.txt').read_text()
assert 'ALL INTEGRITY GATES PASS' in out
assert out.endswith('D106 SUPPORTED 4/4 A-slot=True B-majority=True C-local=True D-nouns=True\n')
for path in ('brief.md','index_line.txt','followups.json'):
    s=Path(path).read_text()
    assert s.endswith('\n')
    if path=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D106')
        assert all(('\n## '+section+'\n') in s for section in ('Verified','What it means','Open questions'))
    if path=='index_line.txt': assert len(s.splitlines())==1
    if path=='followups.json': assert len(json.loads(s))<=2 and all(set(x)=={'title','goal'} for x in json.loads(s))
    vals=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e-?\d+)?(?:/\d+)?%?',s)
    missing=[x for x in vals if x not in out]
    print(path, 'numbers',len(vals),'missing',missing)
    assert not missing
for path in ('PREREG.md','analyze.py','leads.jsonl','poem.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'):
    h=sha256(Path(path).read_bytes()).hexdigest()
    assert out.count(h)==(1 if path in ('poem.txt','leads.jsonl') else 2)
    print('digest matches',Path(path).name)
rows=[json.loads(x) for x in Path('leads.jsonl').read_text().splitlines()]
assert len(rows)==len({x['lead'] for x in rows})==160
assert all(x['seed']==106270001+i and len(x['lead'])==1+[8,12,16,20][i%4] and x['lead'].startswith('~') for i,x in enumerate(rows))
for depth in ('bare','block0','full'):
    line=next(x for x in out.splitlines() if x.startswith(depth+' M/U G11 G01 G10 G00 '))
    a,b,c,d,J,K,I,r,f=map(float,re.findall(r'[+-]?\d+\.\d+',line))
    assert max(abs(x-y) for x,y in zip((a-b,c-d,J-K,I/J,I/a),(J,K,I,r,f)))<0.000003
    print('factorial rounding check',depth,'PASS')
print('Artifact checks PASS')
