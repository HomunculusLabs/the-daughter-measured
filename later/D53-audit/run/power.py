"""Post-inspection power and null sensitivity; conditional on the saved pairs, not new model-generated observations."""
import sys
sys.dont_write_bytecode=True
from base import *
from statistics import NormalDist
sys.stdout=open('power.log','w',buffering=1)
print('DIAGNOSTICS (exploratory). 10000 paired flips, fixed marginal denominators retained within arms; schematic multiplier, not prospective model power.')
print('Flip whole pages within CAT/OWN pairs. Scale treated rates, all members together; compensate uniformly from nonmembers. Hold original random-set comparison cutoff fixed except that same compensation. Optimistic screen rates ignore CI>1 gate. Label .975 permutation quantile as single-test critical for RR under exchangeability.')
N=10000;g=rng(531745);G=len(names)
for window in ['full','10']:
    v,cuts=T.load('pair-'+window+'.pt',weights_only=True,map_location='cpu');A,B=v; n=len(A); blocks=[]; controls=[]
    # matched resampled columns; retain label exchange while measuring resolution of the decision rule
    for k in range(0,N,250):
        w=T.randint(2,(250,n),generator=g).double(); s=w@(A-B)+B.sum(0);blocks.append(T.stack([s,(A+B).sum(0)-s],1));
        if window=='full':
            j=T.randint(n,(250,n),generator=g); bw=T.zeros_like(w).scatter_add_(1,j,T.ones_like(w));controls.append(T.stack([bw@A,bw@B],1))
    flip=T.cat(blocks); perm=flip[:,:,:-1]/flip[:,:,-1:];old=0
    if controls:
        bb=T.cat(controls);br=bb[:,:,:-1]/bb[:,:,-1:]
    for i,grp in enumerate(groups):
        section=slice(old,old+len(grp));old+=len(grp); aa,bbx=perm[:,:,section].unbind(1);u,vv=aa.sum(1),bbx.sum(1); rr=u/vv
        lo=((u[:,None]-aa)/(vv[:,None]-bbx)).min(1).values
        crit=rr.quantile(.975); t=float(cuts[i]); print(window,names[i],f'null RR .975 critical {crit:.4f} critical_random_set {t:.4f} random cutoff exceeds 1.5={t>1.5}')
        if controls:
            r=br[:,:,section].sum(-1); r=r[:,0]/r[:,1];print(f' paired resampling 95% [{r.quantile(.025):.3f}, {r.quantile(.975):.3f}], Bonferroni two-sided over 10: upper {r.quantile(.9975):.3f}, one-sided over 10: upper {r.quantile(.995):.3f}')
        for mult in [1,1.2,1.5,2]:
            alt=rr*mult; mask=(alt>=1.5); rrcrit=t*(1-mult*u)/(1-u);passes=mask&(alt>rrcrit)&(lo*mult>=1.25)
            def fmt(q):return f'{q.double().mean():.2%}'
            print(f' multiplier {mult} reject unity {fmt(alt>crit)} reach 1.5 {fmt(mask)} clear size+specificity+LOO {fmt(passes)}')
print('Raw check baseline from case counts; exact constant-exposure independent-Poisson illustration, not a model for dependent characters.')
# exact 2.5%-tail thresholds, holding observed position control exposure constant, no fitted alternatives.
for lam in (5.9,6.2,2.1):
    def cdf(a,j):return sum(math.exp(-a)*a**k/math.factorial(k) for k in range(j+1))
    crit=next(j for j in range(1,100) if 1-cdf(lam,j-1)<=.025)
    print(f' E0={lam}, threshold {crit}, null alarm {1-cdf(lam,crit-1):.2%}, detect 1.5x {1-cdf(lam*1.5,crit-1):.2%}, power 2x {1-cdf(lam*2,crit-1):.2%}, null P(0) {math.exp(-lam):.2%}')
# Evaluate historical overlap among actual cat cases, not just the aggregate repeated text.
newcats={line.split('\t')[2].replace('⏎','\n').replace('␣',' ') for line in (D/'cats.tsv').read_text().splitlines()[1:]}
oldcats=set()
for path in ['wave2-D08/corpus-fresh','wave4-D26/corpus','wave5-D40/corpus','wave5-D41/corpus','wave5-D42/poems-on','wave5-D42/poems-fresh-on','wave6-D47/poems-fresh-on']:
    oldcats.update(p for p in data(Path('../20261224-'+path+'.jsonl.gz')) if '貓' in p)
print('unique new/old cat texts',len(newcats),len(oldcats),'intersection',len(newcats & oldcats));print('example complete prefix',min((line.split('\t') for line in (D/'cats.tsv').read_text().splitlines()[1:]),key=lambda r:int(r[0]))[2][:15])
print('DIAGNOSTICS COMPLETE',digest(WEIGHT))
