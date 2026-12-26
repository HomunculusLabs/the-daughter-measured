"""D81-v independent specificity and conditional independent-pair power checks (dpy)."""
from pathlib import Path
import sys,math,random,time,os
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.set_default_dtype(torch.float64)
assert os.nice(0)==15
log=Path('controls.log').open('w',buffering=1)
def report(*s):print(*s,file=log);print(*s,flush=True)
d=torch.load('counts.pt',map_location='cpu',weights_only=True)
O=d['obs']; E=d['exp']; K=len(d['abc']); N=int(O.sum()); lab=torch.tensor(d['labels']); idxs=[torch.where(lab==r)[0] for r in range(96,116)]
source=(Path('../20261225-burn-D81')/'output.txt').read_text().splitlines()
# All summands are observed or null-expected matrix entries. No shuffling of outcomes or pairing of unrelated poems.
def eval_groups(group):
    inds=(group[...,None]*K+group[...,None,:]).flatten(-2)
    return O.flatten()[inds].sum(-1),E.flatten()[inds].sum(-1)
refH,refE=eval_groups(idxs[12]);refT=refH/refE
assert int(refH)==775 and round(float(refE),6)==495.680531
report('D81-v: direct matrix specificity; reference',refH.item(),refE.item(),refT.item())
# Conditional binomial cut by independent log-pmf evaluation (no mode recurrence).
# Sum from zero to far beyond the upper end of support with non-negligible mass.
def pmf(p):
    mu=p*N; nmax=math.ceil(mu+20*math.sqrt(mu*(1-p))+80)
    k=torch.arange(nmax+1,dtype=torch.float64)
    mass=(math.lgamma(N+1)-torch.lgamma(k+1)-torch.lgamma(N-k+1)+k*math.log(p)+(N-k)*math.log1p(-p)).exp()
    assert abs(float(mass.sum())-1)<1e-7
    return mass/mass.sum()
g=torch.Generator().manual_seed(81082);trials=torch.full((5000,),float(N));mc=[];theory=[]
for i,ids in enumerate(idxs):
    h,e=eval_groups(ids);p=e.item()/N
    null=pmf(p);tail=null.flip(0).cumsum(0).flip(0);k=int((tail>.025/20).sum())
    assert float(tail[k-1])>.025/20>=float(tail[k]); exact=float(pmf(p*1.57)[k:].sum()); theory.append(exact)
    mcs=[float((torch.binomial(trials,torch.full_like(trials,p*effect),generator=g)>=k).sum())/5000 for effect in (1.,1.57)]
    mc.append(mcs[1]); val=f'{k} {tail[k]:.7f} {mcs[0]:.4f} {mcs[1]:.4f}'
    assert ' '.join(source[132+i].split()[1:])==val,(i,val,source[132+i])
    report('binomial',i+96,'cutoff tail null power:',val,f'log-pmf power {exact:.6f}')
for name,pow in [('Monte Carlo',mc),('direct pmf',theory)]:
    others=[r+96 for r in range(19) if r!=12 and pow[r]<.8]
    report(name,'1.57 independent pair >=80%',f'{18-len(others)}/18','underpowered',others)
    assert others==[112]
# Compare all permuted submatrices directly. Explicitly include er in the max when exposure is high enough.
limit=len(d['X'])*100/30000*100
rg=torch.Generator().manual_seed(81083)
shuf=torch.stack([lab[torch.randperm(K,generator=rg)] for _ in range(5000)])
columns=torch.argsort(shuf,dim=1).split([len(q) for q in idxs],dim=1)
tbl=[eval_groups(c) for c in columns]
H=torch.stack([h for h,e in tbl],dim=1);A=torch.stack([e for h,e in tbl],dim=1)
assert (A>0).all();T=H/A;elig=A>=limit; assert elig.any(dim=1).all()
def score(line,label,values):
    above=int((values>=refT-1e-12).sum());pv=(1+above)/(1+len(values));
    test=f'{above}/{len(values)} >= {refT:.6f}, add-one p={pv:.5f}, median={values.median():.3f}, 95th={values.quantile(.95):.3f}'
    if line: assert test in source[line-1],(test,source[line-1])
    report(label,test)
score(158,'108 slot',T[:,12]);report('Unmatched slot above floor',int(elig[:,12].sum()))
assert str(int(elig[:,12].sum()))+'/5000' in source[158]
score(160,'Max at D51 floor',T.masked_fill(~elig,0).amax(1))
score(None,'Sensitivity excluding er',T[:,:19].masked_fill(~elig[:,:19],0).amax(1))
prng=random.Random(81084);pool=[i for i in range(K) if int(lab[i])!=108];sel=[];seen=0
while len(sel)<2000 and seen<200000:
    draw=torch.tensor([prng.sample(pool,12) for i in range(1000)])
    _,est=eval_groups(draw)
    hits=(est/refE-1).abs()<=.20
    for ii in hits.nonzero().flatten().tolist():
        sel.append(draw[ii]);
        if len(sel)==2000:
            seen+=ii+1;break
    else:seen+=len(draw)
sel=torch.stack(sel);assert len(sel)==2000 and (lab[sel]!=108).all()
h,e=eval_groups(sel);assert ((e/refE-1).abs()<=.20).all()
val=f'{len(sel)} unrelated sets of 12 in {seen} draws, E within 20%, actual {e.min():.2f}..{e.max():.2f}'
assert val in source[161];report(val);score(163,'108-free, matched E',h/e)
report('D81-v specificity and binomial PASS',time.strftime('%F %T %Z'))
