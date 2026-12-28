"""Deliverable and numeric receipt checks; no inference, no file writes."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

s = Path('output.txt').read_text(encoding='utf8')
assert s.endswith('PASS stock, arithmetic, design and digest gates. No weights written.\n')
for f in ('analyze.py','PREREG.md','trace.tsv','poem.txt'):
    assert digest(f) in s
for f in ('brief.md','index_line.txt'):
    text = Path(f).read_text(encoding='utf8')
    if f=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D124')
        assert all(k in text for k in ('## Verified','## What it means','## Open questions'))
    else:
        assert len(text.splitlines())==1
    nums = re.findall(r'D\d+|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',text)
    misses = [n for n in nums if n not in s]
    print(f,len(nums),'numeric tokens, missing from output:',misses)
    assert not misses
with Path('trace.tsv').open(encoding='utf8',newline='') as f:
    rows = list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==3072
for p in ('main','sham','observed'):
    data=[r for r in rows if r['panel']==p]
    assert len(data)==1024 and len({r['seed'] for r in data})==512
    for a,b in zip(data[::2],data[1::2]):
        assert a['seed']==b['seed'] and a['winner']==b['other'] and a['other']==b['winner']
    for name in ['g_a','g_v','dg','dC','minus_dV','dL','g_S','g_T','HL','HS','dH','dpeak','drecentP','dcopyH','dslotH','abs_dg','C_sym_S','C_sym_T']:
        v = mean(float(r[name]) for r in data)
        line=next(x for x in s.splitlines() if x.startswith(p+'.'+name+' '))
        assert line.split()[1]==f'{v:+.7f}',(name,line,v)
    print(p,'balanced trace means present')
followups=json.loads(Path('followups.json').read_text(encoding='utf8'))
assert len(followups)<=2 and all(set(e)=={'title','goal'} for e in followups)
print('Number, trace and deliverable checks passed')
