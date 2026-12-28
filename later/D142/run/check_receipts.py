"""Final greppability, structure and consistency checks. Run via campaign dpy."""
import re, json, hashlib, pathlib, math, csv
from collections import Counter
P=pathlib.Path
def read(k): return P(k).read_text()
text=read('output.txt'); b=read('brief.md'); ix=read('index_line.txt')
assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D142')
assert len(ix.splitlines())==1
for k in ('## Verified','## What it means','## Open questions'): assert b.count(k)==1
for k in ('brief.md','index_line.txt'):
    tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?',read(k)); missing=[q for q in tokens if q not in text]
    print(k,'numeric tokens',len(tokens),'missing',missing); assert not missing
for a in ['analyze.py','report.py','PREREG.md','rematch.py','EXTRA.md','controls.tsv','rematched.tsv','main.pt','ratings.tsv','texts.jsonl.gz','poem.txt','confirm.py']:
    assert hashlib.sha256(P(a).read_bytes()).hexdigest() in text,a
assert len(json.loads(read('followups.json')))<=2
assert 'GATES:' in text and 'END: gates PASS' in text and 'POST HOC TV REMATCH' in text
with open('rematched.tsv') as f:
    a,*rows=csv.DictReader(f,delimiter='\t'); assert a['axis']=='PC' and len(rows)==19
    dev=[abs(float(r[k])/float(v)-1.) for k,v in a.items() if k.endswith('.TV') for r in rows]; assert max(dev)<.001
    for k in ('A.F','A.R','A.L','A.Atn'):
        n=sum(abs(float(r[k]))>=abs(float(a[k])) for r in rows); print(k,n,'/ 19 rematched')
        assert any(line.startswith(k+' PC ') and 'rematched abs' in line and f'>=PC {n}/19' in line for line in text.splitlines())
with open('ratings.tsv') as f:
    counts=Counter((r['arm'],int(r['sense'])) for r in csv.DictReader(f,delimiter='\t')); assert sum(counts.values())==672
    for name in ('B','AO','AM','B:B','AO:B','AM:B','X'):
        q=[counts[name,z] for z in range(3)]; assert sum(q)==96
        assert f'both {name} {q[0]} {q[1]} {q[2]} usable {q[1]+q[2]}/96 fully {q[2]}/96' in text
print('PASS: receipts, headings, control re-tally, reading counts, artifact hashes')
