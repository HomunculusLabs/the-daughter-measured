"""D107 statistical readout. Torch CPU double; bootstraps by poem, never by donor or slot."""
import math
import torch as t
from fresh import note
B=2000; NPERM=9999; MARGIN=.002
GEN=t.Generator().manual_seed(10705)

def bootstrap(*inputs):
    # Same multiplicity across every column from a given page (pair for matching).
    n=len(inputs[0]); assert all(len(v)==n for v in inputs)
    widths=[v[0].numel() for v in inputs]
    flat=t.cat([v.reshape(n,-1) for v in inputs],1)
    sums=[flat.sum(0,keepdim=True)]
    for i in range(0,B,40):
        r=t.randint(n,(min(B-i,40),n),generator=GEN)
        cnt=t.zeros(r.shape).scatter_add_(1,r,t.ones(r.shape))
        sums.append(cnt @ flat)
    return [z.reshape((B+1,)+x.shape[1:]) for z,x in zip(t.cat(sums).split(widths,dim=1),inputs,strict=True)]

def bounds(x):
    assert len(x)==B+1 and x.ndim==1 and t.isfinite(x).all()
    return (x[0].item(),*t.quantile(x[1:],t.tensor([.025,.975])).tolist())

def report(label,x,digits=7):
    mu,lo,hi=bounds(x)
    print(f'{label}: {mu:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
    return mu,lo,hi

def lift(u): return u[...,0]/u[...,1]

def show(label,slots,names=('final','penultimate')):
    l=lift(slots); a,b=l.unbind(1)
    l1=report(label+' '+names[0],a); l2=report(label+' '+names[1],b)
    r=a/b; report(label+' ratio',r)
    return r.log(),l1[1]>1 and l2[1]>1

def predict(fit,ev,train,test):
    # Fit sufficient stats: totals over each poem for each lag, plus paired last-two-inside.
    note('INDEPENDENT LAG FIT — interior slots only, bins 2..9 and 10+; forecast uses held-out lags only')
    n=len(fit); train=train[:,0,:2]; test=test[:,0].reshape(len(ev),2,5).flip(1)  # final, penultimate
    loc=[]; lag=[]; subset=[]; offset=0
    for i,pg in enumerate(fit):
        k=len(pg.hs)-1
        loc.extend([i]*k); lag.extend(j-pg.cue for j in pg.hs[:-1]); offset+=k
        if k>=2: subset.append((i,offset-2,offset-1))
    assert offset==len(train) and min(lag)>=2
    totals=t.zeros((n*9,3)); which=t.tensor(loc)*9+t.tensor(lag).clamp(max=10)-2
    totals.index_add_(0,which,t.cat([train,t.ones(len(train),1)],1)); totals=totals.reshape(n,9,3)
    idx=t.tensor(subset); both=t.zeros(n,2,2); both[idx[:,0]]=train[idx[:,1:]]
    curve,adj=bootstrap(totals,both)
    assert (curve[:,:,2]>0).all()
    for j in range(9):
        tag=str(j+2) if j<8 else '10+'
        report(f'fit internal lag {tag} n={int(curve[0,j,2])} lift',lift(curve[:,j]))
    short=lift(curve[:,:2].sum(1)); far=lift(curve[:,3:].sum(1))
    report('fit short 2–3 lift',short); report('fit far 5+ lift',far)
    decline=report('fit short/far',short/far)[1]>1
    print('fit paired last interior comparison pages',len(idx))
    show('fit last two internal',adj,('earlier','later'))
    lag=t.tensor([[p.hs[-1]-p.cue,p.hs[-2]-p.cue] for p in ev]); assert int(lag.min())>=2
    mix=t.nn.functional.one_hot(lag.clamp(max=10)-2,9).double()
    print('test lags counts in order 2..9 10+ final then penultimate',mix.sum(0).long().tolist())
    print('test mean token lags final, penultimate',lag.double().mean(0).tolist())
    raw=test[:,:,:2]; other=test[:,:,3:]; two=t.tensor([len(p.hs)==2 for p in ev])[:,None,None]
    d,x,counts,byweight,small,big,shortmix,longmix=bootstrap(raw,other,mix,mix*raw[:,:,1,None],raw*two,raw*(~two),mix*two,mix*(~two))
    print('held-out n',len(ev),'2 Han',int(two.sum()),'3+ Han',int((~two).sum()))
    D,_=show('test sound',d); show('test exact',x)
    means=curve[:,:,:2]/curve[:,:,2,None]
    # No response data from the evaluation set enters this forecast.
    P,_=show('lag-only forecast',counts @ means)
    def logs(q): return lift(q)[:,0].log()-lift(q)[:,1].log()
    def summarize(label,D,P):
        a,b,c=report(label+' D log observed',D); f,g,h=report(label+' P log predicted',P)
        report(label+' residual ratio exp(D-P)',(D-P).exp())
        r,l,u=report(label+' residual log D-P',D-P)
        if c<0 or b>0:
            report(label+' fraction P/D',P/D,5); print(label,f'predicted share {f/a:.2%}')
        else: print(label,'fraction unstable, not reported')
        return c<0 and h<0 and f/a>=.5 and -MARGIN<l<=0<=u<MARGIN
    print('Main prediction — matched slots are NOT used to train this forecast')
    predicted=summarize('test',D,P)
    # Conditional transfer: keep each test X mass, replacing only lifts by fit-bin lifts.
    est=(byweight*lift(curve)[:,None,:]).sum(-1)/byweight.sum(-1)
    alt=(est[:,0]/est[:,1]).log(); report('X-weighted forecast ratio',alt.exp())
    report('X-weighted forecast residual ratio',(D-alt).exp())
    for label,dat,ct in [('2-Han',small,shortmix),('3+-Han',big,longmix)]:
        dd,_=show('test '+label,dat); pp=logs(ct @ means)
        report('forecast '+label+' ratio',pp.exp()); report('test '+label+' residual ratio',(dd-pp).exp())
    report('test 2-Han vs longer ratio of end/penultimate ratios',(logs(small)-logs(big)).exp())
    return decline,predicted,bounds(D)[2]<0


def permutation(u,log_obs):
    # Swap page labels within blocks: all donors follow the poem. Use sum and
    # difference so each shuffle gives the full ratio of pooled lifts, not individual ratios.
    g=t.Generator().manual_seed(10706); s=u.sum((0,1)); diff=u[:,0]-u[:,1]; vals=[]
    for start in range(0,NPERM,64):
        shape=(min(64,NPERM-start),len(u)); signs=t.randint(0,2,shape,generator=g,dtype=t.int8).double().mul_(2).sub_(1)
        delta=signs @ diff
        vals.append((lift(s+delta)/lift(s-delta)).log())
    v=t.cat(vals); assert len(v)==NPERM
    extreme=int((v.abs()>=abs(log_obs)).sum()); p=(1+extreme)/(NPERM+1)
    crit=t.quantile(v.abs(),.95).item()
    print('matched reshuffle within pairs two-sided seed 10706:',f'{extreme}/{NPERM}','as extreme; add-one p',f'{p:.6f}',f'critical |log| {crit:.7f}')
    lo,hi=t.quantile(v.exp(),t.tensor([.025,.975])).tolist(); print(f'shuffle central 95% ratio [{lo:.7f}, {hi:.7f}]')
    powers=[]
    for d in [-MARGIN,MARGIN]:
        power=((v+d).abs()>crit).double().mean().item(); powers.append(power)
        print(f'permutation location shift {d:+.3f} log detection {power:.2%} (calibration, not intervention)')
    print('sensitivity at least 80% both ways',min(powers)>=.80)
    return p


def compare(pages,matched):
    # Every even row is the final poem; odd row its distinct longer-line mate.
    n=len(pages)//2; assert n*2==len(pages)==len(matched)
    note('EQUAL LAG PRIMARY — matched whole-poem pairs, draws retained together, conditional on this match')
    u=matched[:,:,:2].mean(1).view(n,2,2); x=matched[:,0,3:].view(n,2,2)
    lag=t.tensor([p.hs[-1]-p.cue for p in pages[::2]])
    bands=[('2–3',lag<=3),('4',lag==4),('5+',lag>=5)]
    bylag=t.stack([u*mask[:,None,None] for _,mask in bands],dim=1)
    avg,ctrl,perband=bootstrap(u,x,bylag)
    names=('final','internal')
    print('matched n',n,'4 donor pairs per block; exact control first pair only; pooled totals M,X both slots',avg[0].tolist())
    logR,_=show('matched sound',avg,names)
    effect,lo,hi=report('matched sound log ratio',logR)
    report('matched lift relative change %',(logR.exp()-1)*100,5)
    per_page=avg[:,:,0]-avg[:,:,1]
    report('difference mean (M-X) final minus internal',(per_page[:,0]-per_page[:,1])/n,9)
    p=permutation(u,effect)
    _,ok=show('matched exact',ctrl,names)
    for j,(label,mask) in enumerate(bands):
        if mask.sum()>=30:
            show(f'matched lag {label} n={int(mask.sum())}',perband[:,j],names)
        else: print('matched lag',label,'too sparse',int(mask.sum()))
    ok=ok and float(matched[:,:,2].mean())>1e-8 and n>=2000
    resolved=p<.05 and (lo>0 or hi<0); bounded=(-MARGIN<lo and hi<MARGIN)
    print('match gates exact both lower>1, TV, n>=2000',ok,'resolved',resolved,'bounded at +/-0.002 log',bounded)
    return ok,resolved,bounded,effect


def results(fit,ev,pages,train,test,matched):
    note('Intervals: 95% percentile, 2000 bootstrap replicates seed 10705; ratios are ratios of sums. All slots and draws of each poem together.')
    decline,pred,within=predict(fit,ev,train,test)
    ok,resolved,bounded,effect=compare(pages,matched)
    if not ok: vote='BLOCKED for interpretation'
    elif decline and pred and bounded and not resolved: vote='SUPPORTED decay account at registered resolution'
    elif not decline and not within and not resolved: vote='NO STRUCTURE at achieved resolution'
    else: vote='PARTIAL'
    print('matched verdict',('suppression' if effect<0 else 'enrichment') if resolved else 'no resolved direction', 'bounded',bounded)
    print('D107 VERDICT',vote,'short>far',decline,'negative within-page contrast',within,'prediction criterion',pred)
