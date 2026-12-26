"""D81 preregistered power audit and shuffled-label controls, no model runs here."""
import sys
sys.dont_write_bytecode=True
import math, random
from statistics import NormalDist
import torch
from prepare import gate
D=torch.float64
T=108-96

def binom_cut(n,p,alpha):
    # P[X>=k]. Build relative to the mode. Going both ways permits normalization
    # with negligible tail loss and avoids evaluating a large binomial coefficient.
    assert 0<p<1
    odds=p/(1-p); mode=int((n+1)*p); down=0.; mass=1.
    for k in range(mode,0,-1):
        mass*=k/(n-k+1)/odds; down+=mass
        if mass<1e-20: break
    upper=[1.]; mass=1.
    for k in range(mode,n):
        mass*=(n-k)/(k+1)*odds; upper.append(mass)
        if mass<1e-20: break
    den=down+sum(upper); acc=0.
    for j in range(len(upper)-1,-1,-1):
        old=acc; acc+=upper[j]
        if acc>den*alpha:
            assert old/den<=alpha<acc/den
            return mode+j+1,old/den
    raise ValueError('upper tail threshold not found')

def share(x): return float(x.double().mean())

def benchmark(h,e,n,tests,z,zm):
    print('\nPower: model 1, local dispersion measured from resampled intact blocks of poems.',flush=True)
    print('Center empirical log errors, keep their dispersion fixed, shift to 1.00 / 1.20 / 1.57. Power=lower CI > 1 (not a threshold on the estimate).')
    print('Monte Carlo shares per 2000 at nominal and familywide Bonferroni; MDE80 = smallest tilt clearing the latter 80% of the time, empirical quantile.')
    print(f'Normal criticals nominal={z:.6f}, familywise={zm:.6f}; nominal upper tails 0.025 and 0.00125; sparse/highly skewed rows approximate.')
    print('row   sd(log) | nominal null / 1.20 / 1.57 | adjusted null / 1.20 / 1.57 | MDE80')
    results=[]
    for i,(_,logs,se,_,_) in enumerate(tests):
        err=logs-logs.mean()
        out=[share(err+math.log(f)>q*se) for q in (z,zm) for f in (1.,1.20,1.57)]
        md=math.exp(zm*se-float(err.quantile(.20)))
        results.append(out+[md]); name=str(96+i) if i!=19 else 'er'
        print(f'{name:3s}  {se:.6f}   '+' '.join(f'{v:.4f}' for v in out[:3])+'    '+' '.join(f'{v:.4f}' for v in out[3:])+f'   {md:.3f}')
    others=[i for i in range(19) if i!=T]
    for j,shift in [(4,'1.20'),(5,'1.57')]:
        un=[i+96 for i in others if results[i][j]<.8]
        print(f'Cluster power >=80% at {shift} (adjusted): 108={results[T][j]:.4f}; {len(others)-len(un)}/{len(others)} others, underpowered={un}')
    print(f'Adjusted cluster null, 108: {results[T][3]:.4f}; other finals range {min(results[i][3] for i in others):.4f}..{max(results[i][3] for i in others):.4f}; control 108 MDE80={results[T][-1]:.3f}.')
    print('\nPower: model 2, 5000 independent-binomial trials per cell, fixed pair count and E. Not assumed for actual CIs.')
    print('Target upper tail <=0.025/20, discrete conservative count cutoff. Model conditions on the observed chance count; poem clustering and changes in E omitted.')
    g=torch.Generator().manual_seed(81082); ns=torch.full((5000,),float(n),dtype=D)
    def sim(p,k):
        return share(torch.binomial(ns,torch.full_like(ns,p),generator=g)>=k)
    # Check recurrence against direct sum at small n for a tail away from rounding ties.
    cutoff,tail=binom_cut(12,.25,.01)
    direct=sum(math.comb(12,j)*.25**j*.75**(12-j) for j in range(cutoff,13))
    gate(abs(tail-direct)<1e-14 and direct<=.01<direct+math.comb(12,cutoff-1)*.25**(cutoff-1)*.75**(13-cutoff),'binomial threshold validated against exact small case')
    print('row | smallest H | actual tail | simulated null | simulated power 1.57')
    sims=[]
    for i in range(20):
        p=float(e[0,i])/n; k,tail=binom_cut(n,p,.025/20); fpr=sim(p,k); power=sim(p*1.57,k)
        sims.append((fpr,power)); name=str(i+96) if i<19 else 'er'
        print(f'{name:3s}  {k:7d}   {tail:.7f}     {fpr:.4f}          {power:.4f}')
    under=[i+96 for i in others if sims[i][1]<.8]
    print(f'Independent-pair 1.57 power >=80%: 108={sims[T][1]:.4f} (null {sims[T][0]:.4f}), {len(others)-len(under)}/{len(others)} other finals, underpowered={under}')
    print('The power models test detecting a nonzero tilt of the given size, not distinguishing 1.57 from 1.5 or from another positive row.')

def shuffles(d,cutoff):
    print('\nNegative controls on the actual vocabulary graph: fixed words, shuffled row labels.',flush=True)
    O,E=d['O'],d['E']; group=d['groups']; K=len(group); actual=d['summary']['tilt']
    # Symmetrize because group assignment is insensitive to order. Stores only O>0.
    G=(O+O.T).triu(1); i,j=torch.where(G>0); value=G[i,j]
    x=d['x'][0]; y=d['y'][0]; n=float(x.sum()); fac=n/(n*n-float(x@y))
    def sums(labels):
        def agg(v): return torch.zeros(len(labels),20,dtype=D).scatter_add_(1,labels,v.expand(len(labels),-1))
        expected=(agg(x)*agg(y)-agg(x*y))*fac
        u=labels[:,i]; same=u==labels[:,j]
        observed=torch.zeros_like(expected).scatter_add_(1,u,same*value)
        return observed,expected
    h0,e0=sums(group[None])
    gate(torch.equal(h0[0],d['h'][0]) and torch.allclose(e0[0],d['e'][0],rtol=1e-12,atol=1e-12),'permutation engine at identity recovers every family')
    gen=torch.Generator().manual_seed(81083); all_max=[]; all_label=[]; all_E=[]
    for u in range(0,5000,40):
        lab=group[torch.stack([torch.randperm(K,generator=gen) for _ in range(40)])]
        H,ex=sums(lab); ratio=H/ex.clamp_min(1e-12)
        # Match D51's E2 convention: the er bucket participates in the familywise max if it clears the floor.
        all_max.append(torch.where(ex>=cutoff,ratio,0.).amax(1))
        all_label.append(ratio[:,T]); all_E.append(ex[:,T])
    def compare(name,z):
        above=int((z>=actual-1e-12).sum()); p=(above+1)/(len(z)+1)
        print(f'{name}: {above}/{len(z)} >= {actual:.6f}, add-one p={p:.5f}, median={float(z.median()):.3f}, 95th={float(z.quantile(.95)):.3f}')
    compare('Shuffled 108 slot (unmatched E)',torch.cat(all_label))
    print(f'Of these, {int((torch.cat(all_E)>=cutoff).sum())}/5000 have E at or above the per-poem floor.')
    compare('Max over eligible groups per shuffled sheet (incl er if eligible)',torch.cat(all_max))
    # Different control: no 108 member may enter any placebo group. Match E but not topic/semantics.
    rng=random.Random(81084); others=[k for k,r in enumerate(group.tolist()) if r!=T]
    e0=float(e0[0,T]); a=[]; count=0; size=int((group==T).sum()); assert size==12
    xs,ys=x.tolist(),y.tolist(); observed=[]
    while len(a)<2000 and count<200000:
        idx=rng.sample(others,size); count+=1
        expected=fac*(sum(xs[k] for k in idx)*sum(ys[k] for k in idx)-sum(xs[k]*ys[k] for k in idx))
        if .80*e0<=expected<=1.20*e0: a.append(idx)
    gate(len(a)>0,'exposure-matched pseudo-families found')
    tab=torch.tensor(a); A=tab[:,:,None]; B=tab[:,None,:]
    obs=O[A,B].sum((1,2)); exp=E[A,B].sum((1,2))
    gate(bool(((exp>=.80*e0)&(exp<=1.20*e0)).all()) and not bool((group[tab]==T).any()),f'{len(a)} unrelated sets of 12 in {count} draws, E within 20%, actual {float(exp.min()):.2f}..{float(exp.max()):.2f}')
    compare('108-free sets matched on expected pair count',obs/exp)
    print('A shuffled sheet can capture genuine lexical clustering; these tail fractions are specificity diagnostics, not word-independent nulls or evidence of a rhyme circuit.')
