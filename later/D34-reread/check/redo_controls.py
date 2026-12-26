"""Diagnostic checks, separate from the registration being verified."""
import sys
sys.dont_write_bytecode=True
from collections import defaultdict, Counter
from math import comb,fsum
import random, torch
from redo_stats import score, multipliers, bounds, report

def binop(n,p,i): return comb(n,i)*p**i*(1-p)**(n-i)

def flags(n,hit):
    low=[k for k in range(n+1) if score(k,n)[1]<.5]
    high=[k for k in range(n+1) if score(k,n)[0]>.5]
    print(f'Wilson n={n}, high identification flag >= {min(high)}/{n}; inverse flag or clear preference defeat <= {max(low)}/{n}.')
    if hit is not None:
        print(f'Observed CUT identification {hit}/{n}, {min(high)-hit} below high flag. Next qualifying count {min(high)}/{n} lower={score(min(high),n)[0]:.6f}.')
    print('Assume independent binary outcomes with true p. Columns: p, P(high), P(low), P(either), P(preference branch passes)')
    for p in [.35,.40,.50,.60,.65,.70]:
        l=fsum(binop(n,p,i) for i in low); h=fsum(binop(n,p,i) for i in high)
        print(f'{p:.2f} {h:.6f} {l:.6f} {l+h:.6f} {1-l:.6f}')

def gain_boundaries(n):
    # Exact integer version of the ideal (infinite resamples) empirical bootstrap test.
    # Given a sample with d discordances, g in CUT's favour, the bootstrap has
    # probabilities (gain,loss,same)=(g,d-g,n-d)/n per draw. Fail if at least
    # 1/40 of the probability is at a contrast <= -3/20 (including equality).
    # Condition on number j of bootstrap discordances; at most k gains then fail.
    # CDF is monotone in g, allowing binary search for the minimum passing g.
    terms=[]
    for j in range(n+1):
        k=(20*j-3*n)//40
        if k>=0:terms.append((j,comb(n,j),[comb(j,h) for h in range(k+1)]))
    norm=n**n
    def passes(d,g):
        a=[g**i for i in range(n+1)];b=[(d-g)**i for i in range(n+1)]
        cdf=0
        for j,c,coeff in terms:
            inner=sum(t*a[h]*b[j-h] for h,t in enumerate(coeff))
            cdf+=c*(n-d)**(n-j)*inner
        return 40*cdf<norm
    bound=[]
    for d in range(n+1):
        lo=-1; hi=d
        while hi>lo+1:
            m=(lo+hi)//2
            if passes(d,m):hi=m
            else:lo=m
        bound.append(hi)
    assert bound[0]==0
    return bound

def operating(rows):
    n=len(rows); critical=gain_boundaries(n)
    print('Diagnostic for top-mark noninferiority only; not joint P3, not a pre-study power calculation. Ideal percentile paired bootstrap using exact empirical tail, strict lower > -0.15; not the 10000-draw verdict.')
    for who,name in [('o','Opus'),('a','Astra')]:
        delta=[(r[who][1]==2)-(r[who][0]==2) for r in rows]
        d=sum(map(abs,delta)); q=d/n
        print(f'{name}: hold probability of discordance at {d}/{n}; at this observed d, need >= {critical[d]} gains; actual {delta.count(1)}.')
        assert delta.count(1)>=critical[d]
        for effect in (0.,-.05,-.15):
            assert abs(effect)<=q
            gainprob=(1+effect/q)/2
            power=fsum(binop(n,q,j)*fsum(binop(j,gainprob,i) for i in range(critical[j],j+1)) for j in range(n+1))
            print(f'If true CUT-ON {effect:+.2f} under i.i.d. pair sampling, P(mark branch passes) {power:.6f}')

def randomize(rows):
    n=len(rows); size=2*n
    ox=[tuple(r['o'][j]==2 for j in (0,1)) for r in rows]
    ax=[tuple(r['a'][j]==2 for j in (0,1)) for r in rows]
    og=sum(map(sum,ox)); ag=sum(map(sum,ax))
    den=(size-og)*ag+(size-ag)*og
    def coeff(y):
        misses=sum((a!=x)+(b!=z) for (a,b),(x,z) in zip(ox,y))
        return 1-misses*size/den
    actual=coeff(ax)
    rng=random.Random(340025);R=10000;sim=[]
    for _ in range(R):
        rng.shuffle(ax);sim.append(coeff(ax))
    sim.sort(); high=sum(x>=actual for x in sim); bar=sum(x>=.30 for x in sim)
    print(f'Binary kappa negative control, Python random seed 340025: {R} permutations of Astra whole-seed blocks, preserving arm and pairing. 95% central range [{sim[250]:.3f}, {sim[9749]:.3f}]. Reached 0.30: {bar}/{R}; reached observed {actual:.3f}: {high}/{R}; plus-one p={(high+1)/(R+1):.8f}.')

def stratified(rows):
    buckets=defaultdict(list)
    for r in rows:
        x,y=map(len,r['text']);buckets[(r['o'][4],r['a'][4],(x>y)-(x<y))].append(r)
    # Number of possible assignments for each match count conditional on margins.
    hist={0:1};den=1
    for sub in buckets.values():
        a=sum(x['a'][2] for x in sub); b=sum(x['o'][2] for x in sub); n=len(sub)
        new=Counter()
        for shared in range(max(0,a+b-n),min(a,b)+1):
            ways=comb(b,shared)*comb(n-b,a-shared); match=n-a-b+2*shared
            for k,v in hist.items():new[k+match]+=v*ways
        hist=new;den*=comb(n,a)
    assert sum(hist.values())==den
    actual=sum(r['a'][2]==r['o'][2] for r in rows)
    probability=sum(v for k,v in hist.items() if k>=actual)/den
    expected=sum(k*v for k,v in hist.items())/den
    print('Exploratory: fix each reader’s CUT vote total within strata of joint forced guesses and sign of length gap.')
    print(f'{len(buckets)} nonempty strata; exact conditional shuffle mean {expected:.3f}/{len(rows)} same choices, observed {actual}/{len(rows)}, nominal one-sided tail {probability:.8g}. Not causal: guesses followed grading.')

def compare_kappa(rows):
    h=multipliers(len(rows))
    def get(stat):
        each=[]
        for r in rows:
            a,b=stat(r['o']),stat(r['a'])
            each.append([sum(a),sum(b),sum(j!=k for j,k in zip(a,b))])
        x,y,w=(h@torch.tensor(each,dtype=h.dtype)).T; size=len(a)*len(rows)
        return 1-size*w/(x*(size-y)+y*(size-x))
    one=get(lambda r:[r[2]]);two=get(lambda r:[r[0]==2,r[1]==2]);diff=bounds(one-two)
    print(f'Exploratory: preference kappa {one[0]:.3f} minus binary top-mark kappa {two[0]:.3f}, paired 95% bootstrap {report(diff)}. Different tasks and margins, not an intrinsic ranking of reader abilities.')

def controls(rows):
    print('\nVERIFIER ONLY: control and sensitivity calculations, never reread verdict gates')
    flags(len(rows),sum(x['a'][4] for x in rows));flags(60,None)
    operating(rows); randomize(rows);stratified(rows);compare_kappa(rows)
    print('These diagnostics assume exchangeable seeds for resampling, not independent readers sampled from a population. They cannot detect earlier file access, cure shared cues or remove time/order drift.')
