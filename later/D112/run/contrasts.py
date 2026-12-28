"""Pre-specified pair design and item-level uncertainty; no reader labels imported."""
import sys
sys.dont_write_bytecode=True
from collections import defaultdict,Counter
from functools import lru_cache
from statistics import mean,median
from math import comb
from random import Random

def one(N,P,cal):
    # A crossing can be uncrossed at weakly lower L1 cost without breaking a common caliper.
    # Optimize number, summed gap, then deterministic IDs.
    N,P=[sorted(v,key=lambda x:(x['lp'],x['id'])) for v in (N,P)]
    @lru_cache(None)
    def go(i,j):
        if not i or not j:return (0,0.0,())
        alt=[go(i-1,j),go(i,j-1)]
        n,p=N[i-1],P[j-1];d=abs(n['lp']-p['lp'])
        if d<=cal:
            a,b,c=go(i-1,j-1)
            alt.append((a-1,b+d,c+((n['id'],p['id']),)))
        return min(alt)
    return go(len(N),len(P))[2]

def match(vs,cal=.15,plus=()):
    byid={a['id']:a for a in vs};bins=defaultdict(list)
    for v in vs:
        if v['arm']=='main' and v['role'] in ('N','P'):bins[tuple(v[k] for k in ('g','h')+plus)].append(v)
    out=[]
    for key,rows in sorted(bins.items()):
        np=one([x for x in rows if x['role']=='N'],[x for x in rows if x['role']=='P'],cal)
        out.extend((byid[n],byid[p]) for n,p in np)
    assert len({v['seed'] for pair in out for v in pair})==2*len(out)
    for n,p in out:
        assert n['role']=='N' and p['role']=='P' and abs(n['lp']-p['lp'])<=cal
        assert all(n[k]==p[k] for k in ('g','h')+plus)
    return out

@lru_cache(None)
def sign(a,b):
    n=a+b
    return min(1,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)

def power(n,win,lose):
    prob=0
    for a in range(n+1):
        for b in range(n-a+1):
            if (a-b)*5>=n and sign(a,b)<.05:
                prob+=comb(n,a)*comb(n-a,b)*win**a*lose**b*(1-win-lose)**(n-a-b)
    return prob

def boot(pairs):
    rng=Random(11227); n=len(pairs); bins=defaultdict(list)
    for a,b in pairs:bins[a['g']].append((b['hit']-a['hit'],a['ready']-b['ready']))
    dif=[[],[]]
    for i in range(20000):
        h=r=0
        for g in sorted(bins):
            v=bins[g]
            for dh,dr in rng.choices(v,k=len(v)):h+=dh;r+=dr
        dif[0].append(100*h/n);dif[1].append(100*r/n)
    for v in dif:v.sort()
    return [(v[499],v[19499]) for v in dif]

def frac(a,b):return f'{a}/{b} ({100*a/b:.1f}%)' if b else '0/0 (NA)'
def rate(vs,k):return frac(sum(v[k] for v in vs),len(vs))
def ci(c):return f'[{c[0]:+.1f}, {c[1]:+.1f}]'

def report(label,pairs,log,ctrl,threshold,interval=True):
    n=len(pairs)
    log('---',label,'pairs',n)
    if not n:
        log('No comparable items; UNRESOLVED');return 'UNRESOLVED'
    names=[a for a,b in pairs];imgs=[b for a,b in pairs]
    d=[b['lp']-a['lp'] for a,b in pairs];ad=[abs(x) for x in d];
    log('balance total Han exact, mean',f"{mean(a['h'] for a in names):.3f}",'lp N P',f"{mean(a['lp'] for a in names):.5f} {mean(a['lp'] for a in imgs):.5f}",'P-N mean / abs mean median max',f'{mean(d):+.5f} {mean(ad):.5f} {median(ad):.5f} {max(ad):.5f}')
    for k,v in [('N',names),('P',imgs)]:
        log(k,'target',rate(v,'hit'),'no match',rate(v,'none'),'other',rate(v,'other'),'ready',rate(v,'ready'),'>=1',rate(v,'sense'),'suffix',rate(v,'suffix'),'strict',rate(v,'strict'))
    counts=Counter((a['hit'],b['hit']) for a,b in pairs);pwin=counts[0,1];nwin=counts[1,0];pval=sign(pwin,nwin)
    gap=100*(pwin-nwin)/n
    rc=Counter((a['ready'],b['ready']) for a,b in pairs);rd=100*(rc[1,0]-rc[0,1])/n
    log('hit both P-only N-only neither',counts[1,1],pwin,nwin,counts[0,0],'exact p',f'{pval:.8g}')
    log('ready both P-only N-only neither',rc[1,1],rc[0,1],rc[1,0],rc[0,0]);
    if interval:
        hc,rcI=boot(pairs)
        log('Recovery P-N pp',f'{gap:+.1f}',ci(hc),'ready N-P pp',f'{rd:+.1f}',ci(rcI))
    else:log('Recovery P-N pp',f'{gap:+.1f}','ready N-P pp',f'{rd:+.1f}')
    good=[(a,b) for a,b in pairs if a['ready'] and b['ready']]
    if good:
        A=[a for a,b in good];B=[b for a,b in good]
        log('both-ready n',len(good),'hit N',rate(A,'hit'),'P',rate(B,'hit'),'P-N pp',f"{100*sum(b['hit']-a['hit'] for a,b in good)/len(good):+.1f}")
    else:log('both-ready n 0')
    if not interval or threshold is None:return 'descriptive'
    loss=gap>=20 and pval<.05;retain=sum(a['ready'] for a in names)*2>=n and rcI[0]>-15
    verdict='UNRESOLVED'
    if ctrl and n>=threshold:
        if loss:verdict='SUPPORTED' if retain else 'PARTIAL'
        elif hc[1]<20:verdict='REFUTED'
    log(label,'controls',ctrl,'required pairs',threshold,'loss condition',loss,'retention condition',retain,'verdict',verdict)
    return verdict
