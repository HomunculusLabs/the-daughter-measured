"""Mechanical receipt checks only. Parse each stored branch as a string.
Usage: dpy check.py after analyze.py; once brief.md exists, checks literals too.
"""
import sys
sys.dont_write_bytecode=True
import os,gzip,json,hashlib,math,csv,re
from pathlib import Path
from contextlib import redirect_stdout

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p):
    with open(p) as f: yield from csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)
def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1.e-10,rel_tol=1.e-10),(x,y)

def check():
    out=Path('output.txt').read_text(); print('output.txt',sha('output.txt'))
    assert 'DECISIONS: 4 paired contrasts; numerical gates PASS' in out
    for p in ['PREREG.md','engine.py','statistics121.py','forks.py','pages.py','analyze.py','writer.log','local.log','pages.log','rollouts.jsonl.gz','local.tsv','sites.tsv','rolls.tsv','forks.jsonl.gz','poem.txt','../20261225-wave7-D53/poems.jsonl.gz','../20261225-burn-D74/stock.txt','../20261225-burn-D74/cut.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        assert sha(p) in out,p
    print('pins OK')
    index=list(table('sites.tsv')); byseed={}
    for i,d in enumerate(index):
        assert i==int(d['pair']); a=int(d['age']); j=int(d['t'])
        for k in ['case','control']:
            txt=json.loads(d[k+'PrefixJSON']); seed=int(d[k+'Seed'])
            assert txt.endswith('。') and len(txt)==j+1 and j-txt.rindex('~')==a
            assert txt.endswith('愛你。')==(k=='case') and seed not in byseed
            byseed[seed]=txt
    n=0
    with gzip.open('../20261225-wave7-D53/poems.jsonl.gz','rt') as f:
        for i,line in enumerate(f,53000001):
            s=json.loads(line)
            if i<=53004096:
                assert (i in byseed)==('愛你。' in s)
                if i in byseed: assert s.index('愛你。')+3==len(byseed[i])
            if i in byseed:
                assert s.startswith(byseed[i]); n+=1
                if n==len(byseed): break
    assert n==len(byseed); print('source prefixes exact',n)
    sums={(int(row['pair']),int(row['mode'])):row for row in table('local.tsv')}
    seen=set(); branches=0
    with gzip.open('forks.jsonl.gz','rt') as f:
        for line in f:
            pair,mode,seed,p,q,tv,u,draws=json.loads(line); key=(pair,mode)
            assert key not in seen; seen.add(key); stored=sums[key]; assert int(index[pair][('case','control')[mode]+'Seed'])==seed
            close(p,stored['p_stock']); close(q,stored['p_cut']); close(tv,stored['TV_cond'])
            assert 0<p<1 and 0<q<1 and 0<tv<1 and len(draws)==2
            for rep in draws:
                assert len(rep)==4
                for i,v in enumerate(rep):
                    assert len(v)==32 and (v[0]=='~')==(i==0) and '＊' not in v; branches+=1
            for kind,measure in [('count',lambda s:s.count('愛你')),('any',lambda s:int('愛你' in s)),('short',lambda s:s[:8].count('愛你'))]:
                value={};lit={}
                for a,b in [(0,0),(1,0),(0,1),(1,1)]:
                    r=(p,q)[a]; expected=literal=0
                    for (draw,dv),rep in zip(u,draws):
                        expected+=sum(measure(v)*w for v,w in zip(rep,[r,(1-tv)*(1-r),tv*(1-r)*(1-b),tv*(1-r)*b]))/len(draws)
                        literal+=measure(rep[0 if draw<r else (1 if dv<1-tv else 2+b)])/len(draws)
                    value[a,b]=expected;lit[a,b]=literal;close(expected,stored[kind+'_f'+str(a)+str(b)])
                for suffix,calc in [('literal_full',lit[1,1]-lit[0,0]),('closure_delta',value[1,0]-value[0,0]),('full',value[1,1]-value[0,0]),('nonclosure',value[1,1]-value[1,0])]:
                    close(calc,stored[kind+'_'+suffix])
    assert len(seen)==len(sums)==n
    print('branch lengths, starts, 4-way recombination, literal sampling and counts OK',branches,'branches')
    raw=iter(table('rolls.tsv')); n=0
    with gzip.open('rollouts.jsonl.gz','rt') as f:
        for i,line in enumerate(f,121000001):
            seed,*poems=json.loads(line); assert len(poems)==10 and i==seed
            for arm,s in zip('none C R S E EC ER all Pre Post'.split(),poems):
                r=next(raw); assert r['arm']==arm and int(r['seed'])==seed and len(s)==81 and s[0]=='~' and '＊' not in s
                assert int(r['count'])==s.count('愛你') and int(r['periods_after_pair'])==s[:-1].count('愛你。') and int(r['closes_after_pair'])==s.count('愛你。~')
                assert int(r['firstYou'])==(s.index('愛你')+1 if '愛你' in s else -1)
                close(r['pageScore'],sum(float(r[k]) for k in ('u0v0','u0v0','u0v1','u1v0','u1v1','u1v1'))/6); n+=1
    assert n==40960 and next(raw,None) is None; print('matched free corpus, observed counts, page weights OK',n)
    for p in ('brief.md','index_line.txt'):
        if Path(p).exists():
            doc=Path(p).read_text(); numbers=re.findall(r'[-+]?\d+(?:\.\d+)?',doc)
            missing=sorted(set(x for x in numbers if x not in out))
            print(p,'numeric tokens',len(numbers),'not in output.txt',missing); assert not missing
            if p=='brief.md':
                assert all(s in doc for s in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
            else: assert len(doc.splitlines())==1
    print('PASS')
with open('verify.txt','w',buffering=1) as file,redirect_stdout(file): check()
print(Path('verify.txt').read_text())
