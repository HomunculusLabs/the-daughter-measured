"""Independent D81 verification: full bootstrap, controls, delta check by delete-one blocks. Run via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from statistics import NormalDist
import time, math, torch, re, json, os
out=Path('stats.log').open('w',buffering=1)
def say(*a):print(*a,file=out);print(*a,flush=True)
torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.set_grad_enabled(False)
assert os.nice(0)==15
child=Path('../20261225-burn-D81'); lines=(child/'output.txt').read_text().splitlines()
d=torch.load('counts.pt',map_location='cpu',weights_only=True)
abc=d['abc']; row=d['labels']; n=len(d['X']);boot=2000
rows=range(96,116); real=range(96,115); others=[r for r in real if r!=108]
ix={r:[i for i,g in enumerate(row) if g==r] for r in rows}
trio=[i for i in ix[108] if abc[i] in '音君心']; rest=[i for i in ix[108] if i not in trio]
Z=NormalDist().inv_cdf(.975); F=NormalDist().inv_cdf(.99875); P=NormalDist().inv_cdf(.9875)
def rng(s):return torch.Generator(device='cpu').manual_seed(s)
def fmt(lo,hi):return f'[{lo:.3f}, {hi:.3f}]'
def logbounds(center,se,z):
    return float(center*math.exp(-z*se)),float(center*math.exp(z*se))
def compare(line,expected):
    canon=lambda x:' '.join(x.split())
    assert canon(expected) in canon(lines[line-1]),(line,expected,lines[line-1])
# Draw identical blocks to compare rounded output, but count multiplicities by bincount.
assert n%2==0
picks=torch.randint(n,(boot,n),generator=rng(81081))
bs=torch.stack([torch.bincount(a,minlength=n) for a in picks]).double()
allw=torch.ones(n);fst=(torch.arange(n)<n//2).double();snd=1-fst
jk=1-torch.eye(n)
w=torch.cat((torch.stack((allw,fst,snd)),bs,jk),dim=0)
assert (bs.sum(1)==n).all()
say(f'Independent stats: seed 81081, {boot} samples, {n} blocks of 100, halves of {n*50}. Bonferroni 95% across 20; 97.5% per contrast. z={Z:.6f}/{F:.6f}/{P:.6f}.')
x=w@d['X'];y=w@d['Y'];N=y.sum(1);H=w@d['hits'];T=w@d['trio']
assert (N==x.sum(1)).all() and (H[:,12]==T.sum(1)).all()
# For every first token, sum other admissible second tokens. Can restrict the two sides independently.
den=(x*(N[:,None]-y)).sum(1)
def same(g):
    q=y[:,g]; return (x[:,g]*(q.sum(1,keepdim=True)-q)).sum(1)*N/den
def across(a,b):
    return (x[:,a].sum(1)*y[:,b].sum(1)+x[:,b].sum(1)*y[:,a].sum(1))*N/den
E=torch.stack([same(ix[r]) for r in rows],dim=1)
assert torch.allclose(E[:,12],same(trio)+same(rest)+across(trio,rest))
B=slice(3,3+boot);J=slice(B.stop,None)
def est(h,e,offset=.5):
    effect=h/e
    logs=torch.log((h+offset)/(e+offset))
    sd=float(logs[B].std()); center=float(logs[0].exp())
    se_jk=float(logs[J].std(correction=0))*math.sqrt(n-1)
    return float(effect[0]),[float(z) for z in effect[1:3]],logs[B],sd,logbounds(center,sd,Z),logbounds(center,sd,F),se_jk
metrics={}
for r in rows:
    g=ix[r]; h=H[:,r-96]; e=E[:,r-96]
    assert h[0]==d['obs'][g][:,g].sum() and math.isclose(float(e[0]),float(d['exp'][g][:,g].sum()),rel_tol=1e-12)
    metrics[r]=est(h,e)
    t,(t1,t2),_,se,ci,sim,sj=metrics[r]
    name=str(r) if r!=115 else 'er'
    val=f'{h[0]:.0f} {e[0]:.2f} {t:.3f} {fmt(*ci)} {fmt(*sim)} {t1:.3f} {t2:.3f} '+''.join(abc[i] for i in g)
    compare(71+r-96,val)
    say(name,val,f'log SE {se:.6f} jackknife {sj:.6f}')
t,halves,logs,se,ci,sim,sj=metrics[108]
summary=json.loads((child/'summary.json').read_text());assert all(abs(a-b)<1e-12 for a,b in zip(summary['ci']+summary['halves'],list(ci)+halves))
verdict='REPLICATED' if ci[0]>1 and min(halves)>1 else 'REFUTED at D51 scale' if ci[1]<1.5 else 'INCONCLUSIVE'
assert summary['verdict']==verdict; compare(67,verdict)
say('D81 registered decision applied to achieved sample:',verdict,'108',f'{t:.3f}',fmt(*ci),'adjusted',fmt(*sim),f'halves {halves[0]:.3f}, {halves[1]:.3f}; includes 1.57 {ci[0]<1.57<ci[1]}, includes 1.5 {ci[0]<1.5<ci[1]}.')
say('Audit only: unsmoothed block jackknife',fmt(*logbounds(t,est(H[:,12],E[:,12],0)[-1],Z)))
for j in (1,2):
    compare(63+j,f'{N[j]:.0f} pairs, {H[j,12]:.0f} vs {E[j,12]:.3f}, tilt {halves[j-1]:.3f}')
cut=100*(n*100)/30000
for key in [0,cut]:
    ranked=sorted([r for r in real if E[0,r-96]>=key],key=lambda r:metrics[r][0],reverse=True)
    s=f'{ranked.index(108)+1}/{len(ranked)}';compare(91,s);say('rank',s,'E >=',key,ranked)
say('D51 floor 100 expected per 30000 (30,000).')
for i,(which,test) in enumerate([('above 1',lambda l,u:l>1),('upper below 1.57',lambda l,u:u<1.57),('lower above 1.57',lambda l,u:l>1.57),('contains 1.57',lambda l,u:l<=1.57<=u)]):
    group=[r for r in others if test(*metrics[r][5])];compare(92+i,str(group));say('Other finals:',which,f'{len(group)}/{len(others)}',group)
for j,selected in enumerate((others,[110])):
    use=[r-96 for r in selected]; pooled=est(H[:,use].sum(1),E[:,use].sum(1)); ratio=t/pooled[0]; s=float((logs-pooled[2]).std()); comp=logbounds(ratio,s,P)
    val=f'comparator tilt {pooled[0]:.3f} (95% {fmt(*pooled[4])}); ratio {ratio:.3f} {fmt(*comp)}'
    compare(97+j,val);say('108 vs',('pooled' if j==0 else '110'),val)
for j,(which,u,v) in enumerate([('trio',T[:,2],same(trio)),('one',T[:,1],across(trio,rest)),('neither',T[:,0],same(rest)),('except trio',T[:,:2].sum(1),across(trio,rest)+same(rest))]):
    r=est(u,v); diff=float((u-v)[0]); share=100*diff/float(H[0,12]-E[0,12])
    val=f'H={u[0]:.0f} E={v[0]:.2f} tilt={r[0]:.3f} 95% {fmt(*r[4])} surplus={diff:.2f} ({share:.2f}% of excess)'
    compare(167+j,val);say(which,val)
ct=0
for i in ix[108]:
    for j in ix[108]:
        if i>=j:continue
        a,b=int(d['obs'][i,j]),int(d['obs'][j,i]);e=float(d['exp'][i,j]+d['exp'][j,i])
        phrase=f'{abc[i]}{abc[j]} {a+b} vs {e:.3f} excess={a+b-e:+.3f} ({(i in trio)+(j in trio)} in triad; {a} forward, {b} reverse)'
        assert sum(phrase in ' '.join(z.split()) for z in lines[171:237])==1;ct+=1
        if (i in trio and j in trio):say(phrase)
say('Every individual dyad matched',ct)
g=ix[108]; y0=y[:,g]; econd=((x[:,g]/(N[:,None]-y0))*(y0.sum(1,keepdim=True)-y0)).sum(1)
alt=est(H[:,12],econd);val=f'E={econd[0]:.2f} tilt={alt[0]:.3f} 95% {fmt(*alt[4])}';compare(238,val);say('conditional',val)
for (r,dist,rule),c in sorted(d['ctrl'].items()):
    eligible,u,v=(w@c).T; raw=est(u,v,0.0); rat=raw[0]
    val=f'next {u[0]*100/eligible[0]:.3f}% ({u[0]:.0f}), alternative {v[0]*100/eligible[0]:.3f}%, next/alt {rat:.3f} {fmt(*raw[4])}'
    if rule=='kept':compare(243+2*int(r==110)+int(dist=='stanza'),val)
    say(r,dist,rule,val,'jackknife',fmt(*logbounds(rat,raw[-1],Z)))
say('Far >=3 lines within poem; stanza >=2 within stanza. Raw vs kept checks first-occurrence dependence, not causal.')
# Bonferroni shift model, include null false positives. Recheck all printed rows and tally the other finals.
power={}
for r in rows:
    delta=metrics[r][2];sd=metrics[r][3];resid=delta-delta.mean(); powers=[]
    for z in [Z,F]:
        lower=(resid-z*sd).exp()
        for lift in [1,1.20,1.57]:powers.append(int((lift*lower>1).sum())/boot)
    power[r]=powers
    mde=1/float(torch.exp(torch.quantile(resid,.20)-F*sd))
    val=f'{sd:.6f} '+' '.join(f'{q:.4f}' for q in powers)+f' {mde:.3f}'
    compare(105+r-96,val);say('power',r,val)
for idx,lift in enumerate(('1.00 null','1.20','1.57'),3):
    low=[r for r in others if power[r][idx]<.80]
    say('Bonferroni, shift',lift,f'108={power[108][idx]:.4f}; {len(others)-len(low)}/{len(others)} others >=80%', ('exceptions '+str(low)) if idx>3 else '')
    if idx>3: compare(121+idx,str(low))
say('D81-v bootstrap/paired/power computations PASS',time.strftime('%F %T %Z'))
