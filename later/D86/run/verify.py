"""D86 receipt checks. Run with dpy verify.py, after analyze.py and the brief. No model import."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, re, hashlib, math, gzip, ast
from collections import defaultdict
import statistics as st

P = Path.cwd()
assert P == Path(__file__).resolve().parent
log = (P/'output.txt').read_text()
brief = (P/'brief.md').read_text()
idx = (P/'index_line.txt').read_text()
summary=[]

def check(label, x):
    if not x:
        raise AssertionError(label)
    summary.append('PASS '+label)

def line(start):
    lines = [s for s in log.splitlines() if s.startswith(start)]
    assert len(lines)==1, (start,len(lines))
    return lines[0]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

check('terminal gate','D86 run complete; integrity gates passed' in log and 'GATE FAIL' not in log and 'Traceback' not in log)
for path in ('analyze.py','PREREG.md','poem_stats.tsv.gz','poem.txt'):
    check(path+' content hash',path+' sha256='+sha(path) in log)
weights = Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
check('live/start/end checkpoint identity',sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and log.count(sha(weights))==2)
check('registered text hash',hashlib.sha256(((P/'PREREG.md').read_bytes().split(b'## Deviations\n')[0]+b'## Deviations\n')).hexdigest() in line('PREREG.md sha256='))
check('first try stopped at range assertion', 'AssertionError' in Path('stopped-range-check.txt').read_text() and 'free generation;' not in Path('stopped-range-check.txt').read_text())
check('ritual exact',ast.literal_eval(line('RITUAL ').split(' ',5)[5]) == Path('poem.txt').read_text())

arms = 'stock F32 F16 T8 G8 H8 T4 T8m G8m H8m'.split()
A = defaultdict(list)
F = defaultdict(list)
with gzip.open('poem_stats.tsv.gz','rt',encoding='utf8') as file:
    rows = csv.reader(file,delimiter='\t')
    header=next(rows)
    for r in rows:
        seed,arm=int(r[0]),r[1]
        assert seed==86000000+len(F[arm]) and len(r)==len(header)==13
        d,l,t,n,b,p = map(int,r[2:8])
        assert 0<=n<=b<=79 and 1<=d<=79 and 0<=l<=40 and 0<=t<=80 and 0<=p<=80
        F[arm].append((d,l,t,n,b,p))
        if r[8]:
            assert arm!='stock' and seed<86000000+2048
            a=tuple(map(float,r[8:]))
            assert all(map(math.isfinite,a)) and 0<=a[0]<=1 and a[1]>=0 and 0<=a[2]<=80 and abs(a[3])<=a[4]+1e-15
            A[arm].append(a)
check('complete paired seed ranges',set(F)==set(arms) and all(len(F[a])==4096 for a in arms) and all(len(A[a])==2048 for a in arms[1:]))

def free(a):
    d,l,t,n,b,p=map(sum,zip(*F[a]))
    return [d/(79*4096),l/4096,t/4096,n/b]

def endpoint(a, label, mean, lim, signed):
    tail=line(label+' '+a+' ').split(' ',2)[2]
    match=re.fullmatch(r'(\S+) \[(\S+), (\S+)\] margin=(\S+) (\S+)',tail)
    m,lo,hi,bar=map(float,match.groups()[:4])
    assert math.isclose(m, mean, rel_tol=1e-8,abs_tol=1e-16) and lim==bar and lo<=hi, (a,label,m,mean)
    floor=-bar if signed else -math.inf
    state='PASS' if lo>=floor and hi<=bar else 'FAIL' if hi<floor or lo>bar else 'UNRESOLVED'
    assert state==match.group(5), (a,label,state)
    return state

def combine(states):
    return 'FAIL' if 'FAIL' in states else 'UNRESOLVED' if 'UNRESOLVED' in states else 'PASS'

for a in arms:
    prefix=[p[-1] for p in F[a]]
    n=prefix.count(80)
    check(f'{a} paired replay counts',f'exact={n}/4096 pct={100*n/4096:.4f}%' in line(f'REPLAY {a} '))
    f=free(a)
    check(f'{a} behavior means',all(f'{z:.8f}' in line(f'HABITS {a} ') for z in f))
    if a=='stock':
        continue
    la=[endpoint(a,lab,st.fmean(row[i] for row in A[a]),margin,False) for i,(lab,margin) in enumerate([('A.mean_TV',0.01),('A.seq_KL',0.02)])]
    lb=[endpoint(a,lab,f[i]-free('stock')[i],margin,True) for i,(lab,margin) in enumerate([('B.distinct',0.015),('B.愛你',0.10),('B.marks',0.20),('B.closure',0.015)])]
    result={'PASS':'SURVIVES','FAIL':'FAILS','UNRESOLVED':'UNRESOLVED'}[combine(la+lb)]
    check(a+' means from stats, CI-margin decisions from output', f'law={combine(la)} habits={combine(lb)} voice={result} passed={(la+lb).count("PASS")}/6' in line(f'RESULT {a} '))
check('frontmatter',brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D86'))
check('brief sections',[l for l in brief.splitlines() if l.startswith('## ')]==['## Verified','## What it means','## Open questions'])
check('one-line index',len(idx.splitlines())==1 and 'D86' in idx and 'PENDING' not in idx)
for k,text in [('brief',brief),('index',idx)]:
    nums=set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',text))
    missing=[v for v in nums if v not in log]
    check(k+' all numeric strings greppable '+str(sorted(nums))+' missing='+str(missing),not missing)
    print(k, 'numeric literals verified',len(nums))
summary.append('ALL PASS | mechanical receipts, not peer review')
(P/'verify.txt').write_text('\n'.join(summary)+'\n')
print(summary[-1])
