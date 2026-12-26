"""D95 receipt checks only. No model import/compute, no edits to artifacts."""
import sys
sys.dont_write_bytecode = True
import re
import math
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd()==ROOT

def text(p):
    return Path(p).read_text(encoding='utf8')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

output = text('output.txt')
rows = output.splitlines()
def line(start):
    matches = [s for s in rows if s.startswith(start)]
    assert len(matches)==1, (start,len(matches))
    return matches[0]

def num(s,prefix):
    return int(re.search(re.escape(prefix)+r'(\d+)',s).group(1))

def percentages(s):
    return [float(x) for x in re.findall(r'(\d+\.\d+)%',s)]

def eq(a,b,tol=0.0101):
    assert abs(a-b)<=tol,(a,b,tol)

assert not any(x.startswith('FAIL') or re.search(r'\b(?:nan|inf)\b',x,re.I) for x in rows)
for name in ('analyze.py','PREREG.md','poem.txt'):
    assert sha(name) in output,name
live = sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert live=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert output.count(live)==2
for marker in ('PASS M1 stock unmasked','PASS V1 stock unmasked','PASS short vs full','PASS ALL test M1','PASS model tensor versions','D95 COMPLETE'):
    line(marker)
print('PASS gates, source/prereg/poem/live weight fingerprints')
N = num(line('PASS test poems='),'steps=')
assert N == num(line('PASS test poems='),'poems=')*80
for tr in 'VM':
    for st in 'E0':
        s = line(f'{tr} stage={st} ')
        vals = list(map(float,s.split(': ')[1].split(' selected')[0].split()))
        assert len(vals)==7 and min(vals)==vals[num(s,'selected ')]
print('PASS validation minima')
classes = ['stanza','stop','marks','person','image','particle','verb','other']
monly = line('test 2048 poems ')
nover = num(monly,'decisions; ')
assert sum(num(line('sample '+c+' '),'n=') for c in classes)==N
assert sum(num(line('overrides '+c+' '),'n=') for c in classes)==nover
rates = {}
for style in ['Mr','Mt','Vr','Vt']:
    for groupkey in ('by-input','by-'+style[0]+'1'):
        counts = []
        rates_here = []
        for c in classes:
            s = line(f'{style} {groupkey} {c} ')
            n = num(s,'n=')
            assert n>0
            vals = percentages(s)
            assert len(vals)==7
            eq(sum(vals[:3]),100,.016)
            eq(vals[0]+vals[1],vals[4],.016)
            eq(vals[0]+vals[5],vals[3],.016)
            counts.append(n); rates_here.append(vals)
            if groupkey!='by-input': rates[style,c] = n,vals
        assert sum(counts)==N
        for column,whole in zip(zip(*rates_here),percentages(line(f'{style} all '))):
            eq(sum(v*n for v,n in zip(column,counts))/N,whole)
print('PASS all raw/tuned partitions, E-return identity, class totals, weighted rates by final and input')
# Rebuild final-class aggregate paths from the independently tabulated spelling rows.
items = []
for r in rows[rows.index(line('SPELLINGS:'))+1:]:
    if not r: break
    f = r.split()
    c,nm,nv = f[2],int(f[3]),int(f[4]); vals=percentages(r)
    assert c in classes and len(vals)==(7 if nm else 0)+(3 if nv else 0),r
    items.append((c,nm,nv,vals))
assert sum(i[1] for i in items)==sum(i[2] for i in items)==N
for c in classes:
    for method,i,j in [('Mr',1,1),('Mt',1,4),('Vt',2,-3)]:
        use = [a for a in items if a[0]==c and a[i]]
        total,comp = rates[method,c]
        assert sum(a[i] for a in use)==total
        for k in range(3): eq(sum(a[3][j+k]*a[i] for a in use)/total,comp[k])
eq(sum(n*v[0] for c,n,z,v in items if n)/N,100*nover/N,.0051)
print('PASS spelling-to-class stability totals, override identities, sample counts')
for c in ['all',*classes]:
    for style in 'rt':
        f = percentages(line(f'V{style}->M1 {c} '))
        assert len(f)==7
        eq(sum(f[:4]),100,.021); eq(f[3]+f[6],100)
        eq(f[3],percentages(line('overrides '+c+' '))[0])
print('PASS local-to-mixed bridge final changes')
tests=[]
for names in [('H1a','H1b'),('H2a','H2b','H2c'),('H3',),('H4a','H4b')]:
    passes = []
    for k in names:
        s = line(k+' ')
        low = float(re.search(r'\[([+-]?\d+\.\d+)',s).group(1))
        bar = float(re.search(r'lower>= (\d+.\d+)',s).group(1))
        if low!=bar: assert s.endswith('PASS=True') == (low>bar and 'power=True' in s),s
        passes.append(s.endswith('PASS=True'))
    tests.append(all(passes))
verdict = line('VERDICT ')
assert str(tests) in verdict and f'{sum(tests)}/4' in verdict
print('PASS prereg threshold decisions',verdict)
if '--receipts-only' not in sys.argv:
    brief,idx = text('brief.md'),text('index_line.txt')
    assert len(idx.splitlines())==1 and f'{sum(tests)}/4' in idx
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert all(brief.count(s)==1 for s in ['## Verified','## What it means','## Open questions'])
    # Check the exact table cells against the right row/column, not just token presence.
    tb=[s for s in brief.splitlines() if s.startswith('| ') and 'Final winner' not in s]
    assert len(tb)==18
    for j,s in enumerate(tb):
        tr = 'M' if j<9 else 'V'
        cl = (classes+['all'])[j%9]
        suffix = 'all ' if cl=='all' else f'by-{tr}1 {cl} '
        raw,tuned = [line(f'{tr}{b} '+suffix) for b in 'rt']
        assert num(raw,'n=')==num(tuned,'n=')==int(s.split('|')[2].strip()), s
        r,t=percentages(raw),percentages(tuned)
        expected = [r[0],r[4],*t[:3]]
        if tr=='M': expected.append(percentages(line(f'overrides {cl} '))[0])
        assert percentages(s)==expected,(s,expected)
    print('PASS brief table cell counts and percentages == output by track, row and column')
    for label,doc in [('brief.md',brief),('index_line.txt',idx),('followups.json',text('followups.json'))]:
        tokens = sorted(set(re.findall(r'[+-]?\d+(?:\.\d+)?%?',doc)))
        absent = [tok for tok in tokens if tok not in output]
        assert not absent, (label,absent)
        print(f'PASS {label} every numerical token ({len(tokens)} unique) literal in output.txt')
print('PASS receipt checks complete. Not an independent scientific review.')
