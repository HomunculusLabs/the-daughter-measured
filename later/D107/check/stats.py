"""D107-v recalculation from verified tables, including matching RNG to compare printed quantiles."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, gzip, re
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
dir0=Path('../20261227-burn-D107')
f=Path('stats.txt').open('w',buffering=1)
def say(*args): print(*args,file=f); print(*args,flush=True)
original=(dir0/'output.txt').read_text().splitlines()
with gzip.open(dir0/'prefixes.txt.gz','rt') as fh: text=[x.rstrip('\n').replace('⏎','\n') for x in fh]
code={c:k for k,c in enumerate(sorted(set(''.join(text))))}

def data(key):
    vals=[]
    with gzip.open(dir0/(key+'.tsv.gz'),'rt') as fh:
        next(fh)
        for row in fh:
            v=row.split(); pg,s,q,u,L,h=map(int,v[:6]); words=text[s-1071227001]
            vals.append((pg,s,min(10,L)-2,h,code[words[u-1]],code[words[q]],float(v[9]),float(v[10]),float(v[12]),float(v[13])))
    y=t.tensor(vals)
    return y[:,:6].long(),y[:,6:].contiguous()

# Ratios computed as pooled cross-products, not as averages of lifts.
def ratio(z): return (z[...,0,0]*z[...,1,1])/(z[...,0,1]*z[...,1,0])
def lift(z): return z[...,0]/z[...,1]
checked=set()
def compare(line,x,prec=7):
    assert x.ndim==1 and t.isfinite(x).all()
    q=t.quantile(x[1:],t.tensor([.025,.975])); est=x[0].item()
    text=f'{est:.{prec}f} [{q[0]:.{prec}f}, {q[1]:.{prec}f}]'
    src=original[line-1]; assert src.endswith(text),(line,src,text)
    checked.add(line); say(f'{line} verified',src[:-len(text)]+text)
    return est,float(q[0]),float(q[1])
def triple(line,z):
    for j in [0,1]: compare(line+j,lift(z[:,j]))
    return compare(line+2,ratio(z))

def multiplicity(n,k,g):
    idx=t.randint(n,(k,n),generator=g)+t.arange(k)[:,None]*n
    return t.bincount(idx.flatten(),minlength=k*n).view(k,n).double()

def boot(z,g,b=2000):
    n=len(z); parts=[z.sum(0).flatten()[None]]
    for j in range(0,b,32): parts.append(multiplicity(n,min(b-j,32),g) @ z.reshape(n,-1))
    return t.cat(parts).reshape(-1,*z.shape[1:])

def permutation(z,seed,ndraw,batch,primary):
    n=len(z); total=z.sum((0,1)); observed=ratio(z.sum(0)).log().abs(); scores=[]
    for i in range(0,ndraw,batch):
        flag=t.randint(2,(min(ndraw-i,batch),n),dtype=t.int8,generator=seed).double()
        final=flag@z[:,0]+(1-flag)@z[:,1]
        scores.append(ratio(t.stack([final,total-final],dim=1)).log())
    y=t.cat(scores); exc=int((y.abs()>=observed).sum()); pv=(1+exc)/(1+len(y))
    say('within-pair swaps',f'{exc}/{len(y)}',f'plus-one two-sided p = {pv:.6f}')
    if primary:
        assert exc==477 and f'{pv:.6f}' in original[194]
        cut=t.quantile(y.abs(),.95); assert f'{cut:.7f}' in original[194]
        lo,hi=t.quantile(y.exp(),t.tensor([.025,.975])).tolist()
        assert f'[{lo:.7f}, {hi:.7f}]' in original[195]
        say('Exchange critical |log R|',f'{cut:.7f}','central 95%',lo,hi)
        for i,d in enumerate([-.002,.002]):
            rate=((y+d).abs()>cut).double().mean().item(); assert f'{rate:.2%}' in original[196+i]
            say(f'location-shift detection {d:+.3f} => {rate:.2%} (not power against every alternative)'); assert rate>.8
    else: assert exc==1969 and f'{pv:.6f}' in original[231]
    return pv

def analytic(z,name):
    # Independent delta-method sensitivity to the paired row/poem distribution.
    n=len(z); v=z/z.mean(0); cf=v[:,0,0]+v[:,1,1]-v[:,0,1]-v[:,1,0]
    se=cf.std().item()/math.sqrt(n); u=math.log(ratio(z.sum(0)).item())
    say('Sensitivity only (paired delta approximation)',name,'logSE',se,'ratio 95%',math.exp(u-1.96*se),math.exp(u+1.96*se),'nominal p',math.erfc(abs(u/se)/math.sqrt(2)))

fi,fd=data('fit'); ei,ed=data('test'); mi,md=data('matched')
n=int(fi[:,0].max())+1; nt=len(ei)//2; np=len(mi)//8
say('read fit/test poems and blocks',n,nt,np)
assert len(fi)==int((fi[fi[:,0].unique(return_counts=True)[1].cumsum(0)-1,3]-1).sum())
r=t.Generator().manual_seed(10705)
# Construct one row per poem. No individual slot, donor or arm independently bootstrapped.
fp=t.zeros(n,31)
for j in range(9):
    mask=fi[:,2]==j
    fp[:,j*3:j*3+3].index_add_(0,fi[mask,0],t.cat([fd[mask,:2],t.ones(int(mask.sum()),1)],1))
ends=t.where(t.cat([fi[1:,0]!=fi[:-1,0],t.tensor([True])]))[0]
use=ends[fi[ends,3]>2]; fp[fi[use,0],27:]=t.cat([fd[use-1,:2],fd[use,:2]],1)
assert len(use)==8321
fb=boot(fp,r); curve=fb[:,:27].view(-1,9,3); mu=curve[:,:,:2]/curve[:,:,2:]
for j in range(9):
    assert 'n='+str(int(curve[0,j,2]))+' ' in original[138+j]
    compare(139+j,lift(curve[:,j]))
short=curve[:,:2,:2].sum(1); far=curve[:,3:,:2].sum(1)
compare(148,lift(short)); compare(149,lift(far)); decline=compare(150,lift(short)/lift(far))[1]>1
triple(152,fb[:,27:].view(-1,2,2))
bylag=fp[:,:27].reshape(n,9,3)[:,:,:2]; sf=t.stack([bylag[:,:2].sum(1),bylag[:,3:].sum(1)],dim=1)
analytic(sf,'fit short/far')
# Hold the test lag histogram, then resample both fit and test independently, preserving end/previous dependence.
E=ei.view(nt,2,-1).flip(1); V=ed.view(nt,2,4).flip(1); real=V[:,:,:2]; small=E[:,0,3]==2
L=t.nn.functional.one_hot(E[:,:,2],9).double(); assert str(L.sum(0).long().tolist()) in original[154]
say('Test lag counts [2..9,10+] final then previous:',L.sum(0).long().tolist())
assert int(small.sum())==7731 and int((~small).sum())==22043
table=t.cat([V,L,L*V[:,:,1,None],real*small[:,None,None],L*small[:,None,None]],dim=-1)
rows=boot(table,r); main,ctrl,ct,xmass,two,htwo=rows.split([2,2,9,9,2,9],-1)
trip_main=triple(158,main); triple(161,ctrl)
D=ratio(main).log(); forecast=t.einsum('bdk,bkm->bdm',ct,mu); P=ratio(forecast).log()
triple(164,forecast); d=compare(168,D); p=compare(169,P); compare(170,t.exp(D-P)); res=compare(171,D-P); frac=compare(172,P/D,5)
analytic(real,'D')
alt=ratio(t.stack([(xmass*lift(mu).unsqueeze(1)).sum(2),xmass.sum(2)],dim=-1))
compare(174,alt); compare(175,ratio(main)/alt)
for line,y,h in [(176,two,htwo),(181,main-two,ct-htwo)]:
    triple(line,y); yh=ratio(h@mu); compare(line+3,yh); compare(line+4,ratio(y)/yh)
compare(186,ratio(two)/ratio(main-two))
# Matched data grouped by pair and averaged across donors, exact only on first donor.
Z=md.view(np,2,4,4); m=Z[:,:,:,:2].sum(2)/4; w=Z[:,:,0,2:]
lag=mi[::8,2]+2
arms=t.stack([m,w]+[m*mask[:,None,None] for mask in [lag<=3,lag==4,lag>=5]],1)
booted=boot(arms,r); sb=booted[:,0]; xb=booted[:,1]
triple(189,sb); u=ratio(sb).log(); est,lo,hi=compare(192,u)
compare(193,100*(ratio(sb)-1),5)
compare(194,(sb[:,0,0]-sb[:,0,1]-sb[:,1,0]+sb[:,1,1])/np,9)
pv=permutation(m,t.Generator().manual_seed(10706),9999,64,True)
triple(200,xb); exact=t.quantile(lift(xb[1:]),.025,dim=0)
for j in range(3): triple(203+j*3,booted[:,2+j])
analytic(m,'matched')
controls=np>=2000 and (exact>1).all().item() and 'matched TV mean' in original[134] and float(original[134].split()[3])>1e-8
sign=pv<.05 and (lo>0 or hi<0); bounded=lo>-.002 and hi<.002
explains=d[2]<0 and p[2]<0 and frac[0]>=.5 and -.002<res[1]<=0<=res[2]<.002
assert controls and decline and d[2]<0 and not explains and not sign and bounded
say('D107 decision independent: controls pass, short/far passes, within deficit passes, prediction fails, matched bounded but sign unresolved. PARTIAL.')
# Recreate diagnostics, no vote. Keep PRNG call order for decimal-level verification.
g=t.Generator().manual_seed(107071)
permutation(m,g,39999,100,False)
compare(233,ratio(boot(m,g,40000))); compare(234,lift(boot(m[:,0],g))/lift(boot(m[:,1],g))); compare(235,ratio(boot(sf,g,40000)))
selected=set(mi[::8,1].tolist()); mask=t.tensor([v in selected for v in E[:,0,1].tolist()])
assert len(selected)==int(mask.sum())==np
for idx,take in [(236,mask),(237,~mask)]:
    assert f'n={int(take.sum())} ' in original[idx-1]; compare(idx,ratio(boot(real[take],g)))
# Refit shrunken mean M and X from pooled lag and lag x token sums for each bootstrap.
# The one-hot weight for a poem is shared by all that poem's slots, both scores and slot identities.
C=len(code); akeys=[fi[:,2]]+[fi[:,2]*C+fi[:,j] for j in (4,5)]
bkeys=[E[:,:,2]]+[E[:,:,2]*C+E[:,:,j] for j in (4,5)]
fitext=t.column_stack([fd[:,:2],t.ones(len(fd))]); buf=[]
for it in range(101):
    A,B=(t.ones(1,n),t.ones(1,nt)) if not it else (multiplicity(n,20,g),multiplicity(nt,20,g))
    rep=len(A); source=A[:,fi[:,0]]; vals=[ratio((B@real.reshape(nt,4)).view(-1,2,2)).log()]
    for k,(fa,eb) in enumerate(zip(akeys,bkeys)):
        width=9 if k==0 else 9*C
        sums=t.zeros(rep,3,width)
        for j in range(3): sums[:,j].scatter_add_(1,fa[None].expand(rep,-1),source*fitext[:,j])
        if k==0: center=sums[:,:2]/sums[:,2:]; look=center
        else: look=(sums[:,:2]+20*center.repeat_interleave(C,dim=-1))/(sums[:,2:]+20)
        preds=[]
        for a0 in range(2):
            multiplicities=t.zeros(rep,width).scatter_add_(1,eb[:,a0].expand(rep,-1),B)
            preds.append((look*multiplicities[:,None,:]).sum(-1))
        vals.append(ratio(t.stack(preds,dim=1)).log())
    buf.append(t.stack(vals,dim=1))
diag=t.cat(buf)
for k in range(1,4):
    a0=239+(k-1)*3; compare(a0,diag[:,k].exp()); compare(a0+1,(diag[:,0]-diag[:,k]).exp()); compare(a0+2,diag[:,k]/diag[:,0])
compare(248,diag[:,2]-diag[:,3]); say('PASS: interval rows reproduced to target precision',len(checked))
