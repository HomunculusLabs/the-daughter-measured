"""Mechanical package check; no model calls or scientific review."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import csv,json,re

def text(filename): return Path(filename).read_text(encoding='utf8')
def digest(filename): return sha256(Path(filename).read_bytes()).hexdigest()
out=text('output.txt')
for file in ('PREREG.md','pages.py','analyze.py','stock.jsonl','generation.json','plan.jsonl','prefixes.tsv','poem.txt','weighting.py','POSTHOC.md'):
    assert digest(file) in out,file
assert sha256(out.split('\nPOST HOC ONLY')[0].encode('utf8')).hexdigest() in text('POSTHOC.md')
for f in ('brief.md','index_line.txt','followups.json'):
    body=text(f)
    tokens=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:%|\+|/\d+)?',body)
    absent=[x for x in tokens if x not in out]
    print(f,'numeric tokens',len(tokens),'missing',absent)
    assert not absent
brief=text('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D179')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines())==1
follow=json.loads(text('followups.json'))
assert len(follow)<=2 and all(set(f)=={'title','goal'} and all(f.values()) for f in follow)
poems=dict(json.loads(x) for x in text('stock.jsonl').splitlines())
plan=[json.loads(x) for x in text('plan.jsonl').splitlines()]
keys={(p['seed'],p['t']):p for p in plan}
assert len(keys)==len(plan)
expected=set()
for seed,poem in poems.items():
    assert len(poem)==81 and poem.startswith('~')
    for t,c in enumerate(poem[:-1]):
        if c!='。': continue
        a=poem.rfind('~',0,t)
        if a>0 and t-a<=5 and poem[a-1]=='。': expected.add((seed,t))
assert expected==set(keys)
for (seed,t),p in keys.items():
    s=poems[seed][:t+1]
    assert p['marks']==[mo.start()+1 for mo in re.finditer('。~',s)][::-1]
    cand=[b for b in range(1,t) if re.fullmatch('[一-鿿]{2}',s[b-1:b+1])]
    for mark,b in zip(p['marks'],p['donors']):
        assert b==min(cand,key=lambda i:(abs(i-mark),i))
        cand=[x for x in cand if s[x]!=s[b]]
    if not p['full']: assert not cand
    for h in ('H','Hminus','Hplus'):
        if h not in p: continue
        assert len(set(p[h]))==p['k'] and not set(p[h])&set(p['donors'])
        for j,l,b in zip(p['marks'][1:],p[h],p['donors'][1:],strict=True):
            assert abs(l-j)<=(2 if h=='H' else 3) and s[l]!=s[b] and re.fullmatch('[一-鿿]',s[l])
with open('prefixes.tsv',newline='') as f:
    data=list(csv.DictReader(f,delimiter='\t'))
assert [(int(r['seed']),int(r['t'])) for r in data]==[key for key,p in keys.items() if p['full']]
assert 'D179 verdict: SUPPORTED' in out and 'PASS numerical checks' in out
print('Package, registered receipt, all text-only selections, complete case keys and citation lookup OK.')
