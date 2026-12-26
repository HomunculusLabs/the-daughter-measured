"""Mechanical receipt checks, no model inference. Run through campaign dpy after filing locally."""
from pathlib import Path
import re, json, hashlib, sys
class Both:
    def __init__(self): self.f=Path('verify.txt').open('w',encoding='utf8',buffering=1)
    def write(self,s): self.f.write(s); return sys.__stdout__.write(s)
    def flush(self): self.f.flush(); sys.__stdout__.flush()
sys.stdout=Both()
s=Path('output.txt').read_text()
assert 'END D83 checks PASS' in s and 'GATES PASS' in s and 'END FOCUS' in s and 'END MAIN' in s
assert 'GATE exact logit ledgers' in s and 'D30 poster' in s
reports={p:Path(p).read_text() for p in ('brief.md','index_line.txt')}
assert len(reports['index_line.txt'].splitlines())==1
assert all(tok in reports['brief.md'] for tok in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'))
# Technical correction: a raw substring test matched the method word 'appending'.
assert not re.search(r'\b(pending|running|interim)\b',reports['brief.md'].lower())
assert 'REGISTERED whole' in s
wfile=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
h=hashlib.sha256(wfile.read_bytes()).hexdigest()
assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and s.count(h)>=4
print('PASS weight SHA-256 final readback',h)
lock=hashlib.sha256(Path('PREREG.md').read_bytes().split(b'\n## Run notes')[0]).hexdigest()
assert lock=='910864110a504b3d976a67591ea829bf49f6c30d6bea12250fbcaa96dd879db9' and lock in s
print('PASS original protocol SHA-256',lock)
rows=[json.loads(p) for p in Path('stock.jsonl').read_text().split('\n') if p]
assert all(len(r)==81 and r.startswith('~') and '＊' not in r for r in rows)
counts=(len(rows),sum(len(r)-2 for r in rows),sum(r[1:-1].count('愛') for r in rows),sum(r.count('愛你') for r in rows))
assert ('poems %d available starts %d natural 愛 %d actual 愛你 %d'%counts) in s
print('PASS corpus counts',counts)
subjects=[re.search('[我你]愛',r[:-1]) for r in rows]; subjects=[m[0][0] for m in subjects if m]
key=f'pages {len(subjects)} native 我 {subjects.count("我")} native 你 {subjects.count("你")}'
assert key in s
print('PASS subject sample',key)
for label in ('raw','sampler'):
    r=s.split(label+' toggle:')[1].splitlines(); xx=[float(u.split()[4]) for u in r[1:5]]
    r11,r10,r01,r00=xx; d1=(r01-r11+r00-r10)/2; d2=(r10-r11+r00-r01)/2
    line=next(a for a in r if a.startswith('off-minus-on'))
    for k,v in [('first',d1),('second',d2),('share1',d1/(d1+d2))]:
        z=float(line.split(k+' ')[1].split()[0]); assert abs(z-v)<.000006
    print('PASS local toggle identity using printed rates:',label)
paths=sum(float(q.split()[2]) for q in s.splitlines() if re.match(r'^(v|cp) (v|cp) ',q))
raw=float(s.split('raw toggle:')[1].splitlines()[1].split()[4]); assert abs(raw-paths)<.000004
print('PASS source paths')
for line in s.splitlines():
    if line.startswith('Ritual 20261225'):
        assert json.loads(line.split(': ',1)[1])+'\n'==Path('poem.txt').read_text(); break
else: raise ValueError('missing ritual')
errors=[]
for name,report in reports.items():
    tokens=sorted(set(re.findall(r'(?<![0-9.])[+-]?\d+(?:\.\d+)?%?',report)))
    for token in tokens:
        pattern=r'(?<![0-9.])'+re.escape(token)+r'(?!\d|\.\d)'
        hits=[i for i,a in enumerate(s.splitlines(),1) if re.search(pattern,a)]
        if not hits: errors.append((name,token))
        print(name,token,'lines',hits[:5])
    print(name,'distinct numeric literals checked',len(tokens))
print('Missing',errors)
assert not errors
print('Receipt checks PASS')
