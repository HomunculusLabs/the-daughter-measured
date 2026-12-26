"""Resolve differences in the argmin moment, a diagnostic only. dpy after screen.py."""
import sys
sys.dont_write_bytecode=True
from decimal import Decimal as Q,getcontext
import csv,math
from collections import Counter
from pathlib import Path
from screen import digest,ref,parts,hist,texts,split,show,unshow,evaluate,tick
getcontext().prec=60

def high_precision(w,tab,d):
    edge=[w[i:i+5] for i in range(len(w)-4)];internal=[g[:-1] for g in edge[1:]]
    multi={x for x,n in Counter(g[:4] for g in set(edge[1:])).items() if n>1}
    vals=[Q(1)]
    for r in range(1,min(d,32)+1):
        total=Q(0)
        for i in range(81-len(w)):
            num=math.prod(tab[g][i+j] for j,g in enumerate(edge))
            if not num:continue
            denom=Q(1)
            for j,u in enumerate(internal,1):
                n=tab[u][i+j];b=min(r,n) if u in multi else 1
                denom*=Q(math.perm(n,b))**(Q(1)/b)
            total+=Q(num)/denom
        vals.append(total**r/math.perm(d,r))
    return vals

def say(*args):
    print(*args,flush=True)
    with open('ties.log','a') as f:print(*args,file=f)

if __name__=='__main__':
    Path('ties.log').write_text('')
    say('D89-v numerical follow-up (descriptive only, no eligibility change)',digest('ties.py'))
    ds={}
    with (ref/'spans.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            d=int(row['D']);mu=float(row['mu4']);w=unshow(row['span'])
            if not d:continue
            edges={w[i:i+5] for i in range(1,len(w)-4)};amb=len({e[:4] for e in edges})!=len(edges)
            # Without conflicting internal successors, consecutive bounds have ratio mu/(d-r+1).
            if amb or (abs(mu-round(mu))<1e-9 and max(1,d-31)<=round(mu)<=d):
                ds[w]=d,int(row['r4']),float(row['padj4'])
    say('Orders 2 and 3 agree on minimizing moment throughout. Order 4 possible ties to revisit',len(ds),tick())
    tab=hist(texts()[split:],ds,(4,5));different=0
    for w,(d,orig,adj) in ds.items():
        r=evaluate(w,4,tab,d,120662)[5]
        if r!=orig:
            bs=high_precision(w,tab,d);aa=min(bs);gap=max(bs[r],bs[orig])/aa-1
            say(show(w),'D',d,'r4 original',orig,'replicated',r,'high-precision relative excess over best',gap,'adj',adj,'tied (within 1e-40)',[j for j,b in enumerate(bs) if abs(b/aa-1)<Q('1e-40')])
            assert gap<Q('1e-10');different+=1
    assert different==2
    say('Bound differences negligible; decisions unchanged. ARGMIN CHECK PASS',tick())
