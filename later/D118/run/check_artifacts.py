"""Local receipt/format assertions only. Not independent scientific verification."""
from pathlib import Path
import re,json,csv,hashlib,itertools
from decimal import Decimal

def read(p): return Path(p).read_text(encoding='utf8')
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=read('output.txt'); body=read('brief.md'); idx=read('index_line.txt')
assert out.startswith('D118 ') and 'D118 DONE' in out and 'POSTHOC diagnostics done' in out
assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D118')
assert re.findall('^## (.*)$',body,re.M)==['Verified','What it means','Open questions']
assert len(idx.splitlines())==1
follow=json.loads(read('followups.json')); assert len(follow)<=2 and all(set(q)=={'title','goal'} for q in follow)
for doc in ('brief.md','index_line.txt','followups.json'):
    numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',read(doc)); missing=[v for v in numbers if v not in out]
    print(doc,len(numbers),'number tokens, missing:',missing)
    assert not missing
for p in ('PREREG.md','analyze.py','POSTHOC.md','diagnose.py','matrix.tsv','stems.jsonl'):
    assert digest(p) in out
primary=out.split('\n=== POSTHOC')[0]; assert hashlib.sha256(primary.encode()).hexdigest() in read('POSTHOC.md')
assert out.count(digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))==4
pairs=re.search('^core (.*) independent candidates (.*)$',out,re.M)
pairs=(pairs.group(1)+' '+pairs.group(2)).split(); y=[p[1] for p in pairs]
with open('matrix.tsv',encoding='utf8') as f: rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==2*len(pairs)**2
mat={(r['arm'],r['edit_ending'],r['test_pair']):r for r in rows}
assert set(mat)==set(itertools.product(['CUT','PUT'],y,pairs))
for r in rows:
    def d(k): return Decimal(r[k])
    assert abs(sum(d(k) for k in ['direct','m0','v1','m1','scale'])-d('margin'))<=Decimal('0.00030')
    assert abs(d('word_logodds')-d('competition')-d('margin'))<=Decimal('0.00015')
    assert abs(d('word_logodds')-d('clamp')-d('increment'))<=Decimal('0.00015')
print('Matrix coverage and additive identities within rounding:',len(mat),'rows')
table=[list(map(str.strip,line.split('|')[1:-1])) for line in body.splitlines() if line.startswith('|')]
assert len(table)==len(pairs)+6
for i in [0,1]:
    assert table[2+i]==[y[i]]+[mat[arm,y[i],p]['word_logodds'] for arm in ('CUT','PUT') for p in pairs[:2]]
ctrl=out.split('pair full own max|off| from |rand|95 ownN GmN')[1].splitlines()
for i,p in enumerate(pairs):
    fields=ctrl[i+1].split(); assert fields[0]==p
    best=max((q for q in y if q!=p[1]),key=lambda q: abs(Decimal(mat['CUT',q,p]['word_logodds'])))
    assert fields[4]==best
    assert table[i+6]==[p,fields[1],mat['CUT',p[1],p]['word_logodds'],best+' '+mat['CUT',best,p]['word_logodds'],fields[8]]
print('Brief cells match direct row and column keys, including signs and largest other cuts.')
print('PASS: deliverable layout, greppable numbers, hashes, matrix coverage, table transcriptions.')
