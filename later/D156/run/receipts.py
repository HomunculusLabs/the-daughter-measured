"""Mechanical receipts only. Run with dpy after brief and index exist."""
import sys
sys.dont_write_bytecode=True
import csv, re, json, contextlib, hashlib, math
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median, quantiles

def read(name):
    with open(name,encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))

def sha(name):return hashlib.sha256(Path(name).read_bytes()).hexdigest()

def main():
    out=Path('output.txt').read_text()
    assert 'PREMISE PASS' in out and out.endswith('END D156\n') and 'Traceback' not in out
    for p in ['analyze.py','simulate.py','scatter.cpp','PREREG.md','predictions.tsv','observed.json','worlds.tsv','witness.tsv','poem.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        assert sha(p) in out
        print('hash checked',Path(p).name,sha(p))
    assert sha('PREREG.md')=='0994ce799df22b9ce4f1186dfa6ea20b651d15979b63c1f5030eb52f59e9735f'
    assert sha('attempt1.cpp.txt') in Path('attempt1.txt').read_text() and sha('attempt1.py.txt') in Path('attempt1.txt').read_text()
    witness=read('witness.tsv'); identities=[]
    for g in ['8.5','12.29']:
        a=[r for r in witness if r['target']==g]; assert len(a)==384
        t,s,b,c,z=[[int(x[k]) for x in a] for k in ['T','S','B','C','shared']]
        assert t==list(map(sum,zip(z,b))) and s==list(map(sum,zip(z,c)))
        assert min(z+b+c)>=0 and s[2:]==sorted(s[2:],reverse=True) and t[:2]==s[:2]
        assert sum(t)==57330 and sum(s)==60003
        u=list(map(sum,zip(b,c)));assert abs(100*sum(u)/sum(t)-float(g))<.0001+100/sum(t)
        identities.append((t,s,[i for i,v in enumerate(u) if v]))
        print('counterexample',g,'gross',sum(u),'L1',sum(abs(x-y) for x,y in zip(t,s)),'types',len(identities[-1][-1]))
    assert identities[0]==identities[1]
    data=read('worlds.tsv');cal=defaultdict(list);test={};groups=defaultdict(list)
    for r in data:
        src=r['family'];b=r['bin'];j=r['rep'];arm=r['arm']
        G=100*(int(r['B'])+int(r['C']))/57330
        assert G==float(r['G']) and int(b)<=G<int(b)+2 and int(r['Han'])>=256
        if r['split']=='fit':cal[src].append((float(r['V']),float(r['Q']),G))
        else:
            test[src,b,j,arm]=r
            groups[src,b,j].append(r)
    assert len(test)==2800 and len(data)==4144 and list(map(len,cal.values()))==[672,672]
    triples=0
    for key,grp in groups.items():
        if len(grp)==1:continue
        assert {r['arm'] for r in grp}=={'natural','low','high'} and len(grp)==3
        assert len({(r['B'],r['C'],r['T_hash'],r['union_hash'],r['Han']) for r in grp})==1
        assert max(float(r['r']) for r in grp)==float(next(r for r in grp if r['arm']=='high')['r'])
        triples+=1
    assert triples==560;print('paired stress triples',triples)
    def iqr(xs):
        q=quantiles(xs,n=4,method='inclusive');return q[2]-q[0]
    scales={s:[iqr([t[i] for t in c]) for i in range(2)] for s,c in cal.items()}
    def check(bank,m,x,y):
        a,b=scales[bank]
        def distance(r):
            if m=='V':return abs(x-r[0])
            if m=='Q':return abs(y-r[1])
            return math.hypot((x-r[0])/a,(y-r[1])/b)
        subset=sorted(cal[bank],key=distance)[:60]
        q=quantiles([s[-1] for s in subset],n=40,method='inclusive')
        return q[0],q[19],q[-1]
    actual=json.loads(Path('observed.json').read_text())['obs']
    for c in cal:
        for m in 'VQJ':
            a,b,d=check(c,m,*actual);tag=f'{c}:{m} {b:.2f}% [{a:.2f}, {d:.2f}]';assert tag in out;print('inversion',tag)
    pred=read('predictions.tsv');seen=Counter();counts=defaultdict(list)
    for i,r in enumerate(pred):
        key=r['source'],r['bin'],r['rep'],r['arm'];obs=test[key];c,m=r['cal'],r['measure']
        seen[key,c,m]+=1
        y=float(r['truth']);assert y==float(obs['G'])
        lo,md,hi=[float(r[t]) for t in ('lo','median','hi')];assert lo<=md<=hi
        hit=lo<=y<=hi;assert hit==int(r['covered'])
        counts[(key[-1],c,key[0],m)].append((hit,md-y,hi-lo))
        if i%37==0:
            alt=check(c,m,float(obs['V']),float(obs['Q']))
            assert max(abs(u-v) for u,v in zip(alt,[lo,md,hi]))<1e-9
    assert len(seen)==len(test)*6==len(pred) and set(seen.values())=={1}
    for (arm,c,s,m),a in counts.items():
        k=sum(x[0] for x in a);n=len(a);bias=median(x[1] for x in a);err=median(abs(x[1]) for x in a);w=median(x[2] for x in a)
        h=f'{arm} {c}->{s} {m} {k}/{n} {100*k/n:.1f}%'
        assert any(line.startswith(h) and f'bias {bias:+.2f} MdAE {err:.2f} width {w:.2f}' in line for line in out.splitlines())
    print('all predictions',len(pred),'recomputed coverage and errors in',len(counts),'cells; independent interval checks every 37th prediction')
    for name in ['brief.md','index_line.txt']:
        text=Path(name).read_text()
        if name.endswith('md'):
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D156')
            assert all('\n## '+s+'\n' in text for s in ['Verified','What it means','Open questions'])
        else:assert len(text.splitlines())==1
        numbers=set(re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?%?',text));missing=sorted(s for s in numbers if s not in out)
        print(name,len(numbers),'distinct number strings, missing',missing);assert not missing
    print('Receipt checks complete; no independent scientific review implied.')
if __name__=='__main__':
    with open('receipt_checks.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):main()
    print(Path('receipt_checks.txt').read_text())
