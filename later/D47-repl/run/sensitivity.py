"""Conditional power calibration on the measured fresh-ON margins.

These are artificial within-poem assignments, never synthetic poem outputs.
Sampling distribution of the number with both labels is Fisher's noncentral
hypergeometric. Small integer tables allow direct normalization by enumeration.
"""
import math
import torch
from registers import D


def probabilities(n,m,k,theta):
    support=range(max(0,m+k-n),min(m,k)+1)
    mass=torch.tensor([math.comb(m,t)*math.comb(n-m,k-t)*theta**t for t in support],dtype=D)
    return torch.tensor(list(support),dtype=D),mass/mass.sum()


def cal(layout,log):
    seed=374712599; sims=1000; g=torch.Generator().manual_seed(seed)
    # Use n>=2 as in D47. Sort identical layouts together to vectorize sampling.
    grouped,counts=torch.unique(layout[layout[:,0]>=2,:3].long(),dim=0,return_counts=True)
    n,m,k=grouped.repeat_interleave(counts,dim=0).double().T
    E=m*k/n; V=m*k*(n-m)*(n-k)/(n.square()*(n-1))
    log('\nCALIBRATION | SIMULATED JOINT COUNTS, NOT POEMS')
    log(f'seed {seed} | {sims} reallocations per theta | eligible poems {len(n)} | variable margins {int((V>0).sum())} | E0={E.sum():.5f} V0={V.sum():.5f}')
    log('Directions: theta = injected conditional odds ratio. Score threshold 1.645 one-sided. Equivalence = 95% log cluster-delta CI within [0.90,1.10]; high = lower bound >1.10.')
    # One row/cluster. Delta variance of log(sum x / sum y); totals are common
    # to rows, and the linearized contributions sum to zero.
    def describe(label,x,y,x0,y0):
        u=x.sum(1,keepdim=True); v=y.sum(1,keepdim=True)
        se=(((x/u-y/v)**2).sum(1)*len(n)/(len(n)-1)).sqrt()
        point=(u/v).reshape(-1)
        lo=point*torch.exp(-1.96*se); hi=point*torch.exp(1.96*se)
        equiv=int(((lo>=.9)&(hi<=1.1)).sum())
        high=int((lo>1.1).sum())
        log(f'{label} ratio-of-expectations={x0.sum()/y0.sum():.5f} simulated-mean={point.mean():.5f} equivalence={equiv}/{sims} high={high}/{sims} above-one={int((lo>1).sum())}/{sims}')
    for theta in (1.,1.5,2.):
        expected=torch.empty_like(n); a=torch.empty((sims,len(n)),dtype=D)
        pos=0
        for (nn,mm,kk),count in zip(grouped.tolist(),counts.tolist()):
            s,p=probabilities(nn,mm,kk,theta)
            sl=slice(pos,pos+count);pos+=count
            expected[sl]=s@p
            if s.numel()==1: a[:,sl]=s[0]
            else:
                u=torch.rand((sims,count),dtype=D,generator=g)
                a[:,sl]=s[torch.searchsorted(p.cumsum(0),u).clamp_max(len(p)-1)]
            if theta==1.:
                assert abs(E[sl.start]-s@p)<1e-12
                assert abs(V[sl.start]-((s-s@p).square()@p))<1e-12
        assert pos==len(n) and (a<=m).all() and (a<=k).all() and (n-m-k+a>=0).all()
        score=(a.sum(1)-E.sum())/V.sum().sqrt()
        log(f'theta={theta:.1f} score detections={int((score>1.645).sum())}/{sims}, mean z={score.mean():.4f} | fixed margins PASS')
        describe('D47 lift',a,E[None,:],expected,E)
        describe('Overlap RR',a*((n-m)/n),(k-a)*(m/n),expected*((n-m)/n),(k-expected)*(m/n))
    log('Calibration gates PASS: central mean and variance agree with closed form in every layout. Fixed-margins power is not power for a causal claim.')
