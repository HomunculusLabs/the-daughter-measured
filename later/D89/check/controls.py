"""Null and power stress tests for D89-v. Run after screen.py via dpy."""
import sys
sys.dont_write_bytecode=True
import itertools as it, math, random, csv, json, re
from collections import Counter,defaultdict
from pathlib import Path
from screen import (hist,parts,evaluate,clean,strong,texts,split,plant,digest,ref,orig,lens,tick,unshow)

def say(*args):
    print(*args,flush=True)
    with open('controls.log','a') as f:print(*args,file=f)

def tiny(base,k):
    # Enumerate whole arrays directly with fixed first (k+1)-grams, not node permutations.
    # Each labelled text array has equal conditional probability for any common position law.
    N=len(base);L=len(base[0]);l=k+1
    count=[Counter(x[t:t+l] for x in base) for t in range(L-l+1)]
    pre={x[:l] for x in base}
    options={u:[u+''.join(t) for t in it.product('01',repeat=L-l) if all((u+''.join(t))[j:j+l] in h for j,h in enumerate(count))] for u in pre}
    def gen(found):
        if len(found)==N:
            yield tuple(found);return
        for x in options[base[len(found)][:l]]:
            if all(h[x[j:j+l]]>0 for j,h in enumerate(count)):
                for j,h in enumerate(count):h[x[j:j+l]]-=1
                yield from gen(found+[x])
                for j,h in enumerate(count):h[x[j:j+l]]+=1
    worlds=list(gen([]));assert tuple(base) in worlds and len(worlds)>1
    ws={s[i:j] for case in worlds for s in case for i in range(L) for j in range(i+l+1,L+1)}
    table=hist(base,ws,[k,k+1]);amb=0;overlap=0;checked=0;maxerr=0
    for w in ws:
        f=parts(w,k,table)
        if any(y for _,y in f):amb+=1
        supports=[sum(w in x for x in case) for case in worlds]
        windows=[sum(sum(x.startswith(w,j) for j in range(L+1-len(w))) for x in case) for case in worlds]
        overlap+=any(x>y for x,y in zip(windows,supports))
        err=abs(sum(windows)/len(worlds)-math.fsum(a for a,_ in f));maxerr=max(maxerr,err)
        for d in range(1,N+1):
            actual=sum(v>=d for v in supports)/len(worlds)
            bound=evaluate(w,k,table,d,1)[3]
            assert actual<=bound+1e-12,(w,k,d,actual,bound)
            moment=sum(math.perm(v,d) for v in supports)/len(worlds)
            b=math.fsum(a*math.prod(n/math.prod(range(n-min(n,d)+1,n+1))**(1/min(n,d)) for n in y) for a,y in f)**d
            assert moment<=b+1e-10
            checked+=1
    say('Independent exhaustive arrays k',k,'worlds',len(worlds),'words',len(ws),'ambiguous',amb,'overlapping',overlap,'tail/moment checks',checked,'max windows error',maxerr)
    assert maxerr<1e-10 and amb and overlap

def forced(h,n):
    # Re-count every required marginal directly on the new texts. Do not edit the recorded counts.
    rg=random.Random(8901);indices=rg.sample(range(len(h)),50)
    positions=[rg.randrange(81-len(plant)) for _ in indices]
    assert clean(plant) and not any(plant in x for x in h)
    grams={plant[i:i+l] for l in (3,4,5) for i in range(len(plant)-l+1)}
    for mode in ('varied','fixed'):
        for count in (10,50):
            corpus=h.copy()
            for row,t in zip(indices[:count],positions):
                i=t if mode=='varied' else 25
                x=h[row];corpus[row]=x[:i]+plant+x[i+len(plant):]
            s=sum(plant in x for x in corpus);assert s==count
            lookup={}
            for g in grams:
                c=[0]*(81-len(g))
                for x in corpus:
                    if g not in x:continue
                    t=x.index(g)
                    while t!=-1:
                        c[t]+=1;t=x.find(g,t+1)
                lookup[g]=c
            a=evaluate(plant,3,lookup,s,n);b=evaluate(plant,4,lookup,s,n)
            out=f'{mode} n={count} D={s} mu3={a[0]:.9g} lift3={a[1]:.6g} adj={a[3]:.5g} lift4={b[1]:.6g} strong={strong(s,a)}'
            say('Planted, raw length',len(plant),out);assert out in orig

def permute(h,seed):
    # Pair rows that end in equal contexts; represent each permutation by donor indices.
    rng=random.Random(seed);seq=[x[:4] for x in h]
    for t in range(4,80):
        donors=defaultdict(list)
        for j,x in enumerate(h):donors[x[t-3:t]].append(j)
        for g in donors.values():rng.shuffle(g)
        for j,x in enumerate(seq):
            src=h[donors[x[-3:]].pop()]
            seq[j]=x+src[t]
        assert not any(donors.values()) # every donor used exactly once within its own 3-char class
    return seq

def negative(h,ledger):
    n=len(ledger);rows=permute(h,8903)
    seen=Counter();n_hits=0
    for x in rows:
        matched=set()
        for j in range(len(x)-9):
            for l in lens:
                if j+l>len(x):break
                w=x[j:j+l]
                if w not in ledger:break
                matched.add(w)
        if matched:n_hits+=1;seen.update(matched)
    say('Shuffle fixed 4-gram margins by donor bijection, changed',sum(x!=y for x,y in zip(rows,h)),'of',len(rows),'seen',len(seen),'any hit rows',n_hits,tick())
    # Only candidates with enough support and tenfold lift can be positives. Compute
    # their bounds on a new count table from the shuffled corpus; independently check
    # possibility of *any* adjusted bound <1, including strings with low observed D.
    maybe=set();best=1.
    for w,d in seen.items():
        mu=ledger[w];assert mu>0
        # mu_r >= mu, so this optimistic bound lower-bounds the reported bound.
        optimistic=min(r*math.log(mu)-math.log(math.perm(d,r)) for r in range(1,min(d,32)+1))+math.log(n)
        if optimistic<0 or (d>=5 and d/mu>=10):maybe.add(w)
    passed=[]
    if maybe:
        table=hist(rows,maybe,(3,4))
        for w in maybe:
            a=evaluate(w,3,table,seen[w],n);assert math.isclose(a[0],ledger[w],rel_tol=1e-11)
            best=min(best,a[3]);
            if strong(seen[w],a):passed.append(w)
    s=f'tested={n} seen={len(seen)} poems_matching_any={n_hits} strong={len(passed)} min_adjusted_bound={best:.7g}'
    say('Control',s,'exact recalculations after necessary-condition screen',len(maybe));assert s in orig

if __name__=='__main__':
    Path('controls.log').write_text('')
    say('D89-v control audit',digest('controls.py'))
    tiny(['00000000','00010000','10000100','01000110'],2)
    tiny(['000000000','000010000','100000100','010000110'],3)
    h=texts()[split:]
    with (ref/'spans.tsv').open() as f: ledger={unshow(row['span']):float(row['mu3']) for row in csv.DictReader(f,delimiter='\t')}
    forced(h,len(ledger));negative(h,ledger)
    say('CONTROLS PASS',tick())
