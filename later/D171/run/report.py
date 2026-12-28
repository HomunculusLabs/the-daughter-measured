"""D171 prespecified estimators and paired uncertainty. Called only from analyze.py."""
import torch as t
from generate import C,CUES,S,TEMP
from intervene import ARMS, METRICS, CONTROL, MECH, F, err
B=5000
M={k:i for i,k in enumerate(METRICS)}

def boot(x,group,seed):
    # A contributing poem (or fixed matched cluster) gets one bootstrap weight.
    # The denominator is the resampled occurrence count; no independence of repeats.
    n=len(group); assert len(x)==n and n>0 and x.isfinite().all()
    uniq,lab=t.unique(group,sorted=True,return_inverse=True); g=len(uniq)
    shape=x.shape[1:]; vals=t.cat([x.reshape(n,-1),t.ones((n,1),dtype=F)],1)
    by=t.zeros((g,vals.size(1)),dtype=F).index_add_(0,lab,vals)
    gen=t.Generator().manual_seed(seed)
    sims=[]
    for k in range(0,B,128):
        sel=t.randint(g,(min(128,B-k),g),generator=gen)
        w=t.zeros(sel.shape,dtype=F).scatter_add_(1,sel,t.ones(sel.shape,dtype=F))
        totals=w@by
        sims.append(totals[:,:-1]/totals[:,-1:])
    q=t.quantile(t.cat(sims),t.tensor([.0125,.9875],dtype=F),dim=0)
    return t.cat([x.mean(0,keepdim=True),q.reshape((2,)+shape)],0)

def fmt(v): return f'{v[0]:+.7f} [{v[1]:+.7f}, {v[2]:+.7f}]'
def point(v): return ' '.join(f'{float(z):+.7f}' for z in v)
def parts(names,q):return ' '.join(f'{key}={fmt(q[:,i])}' for i,key in enumerate(names))
def select(names,q):return ' '.join(f'{key}={fmt(q[:,M[key]])}' for key in names)

def decision(q,supported):
    if not supported:return 'UNDERPOWERED'
    if (q[1]>0).all():return 'SUPPORTED'
    if (q[2]<=0).any():return 'REFUTED'
    return 'UNRESOLVED'

def amplify(q,n):
    if n<40:return 'UNDERPOWERED'
    if (q[1]>0).all():return 'HIGHER'
    if (q[2]<0).all():return 'OPPOSITE'
    return 'UNCERTAIN'

def handle_all(d,jobs,out,diagonal,log):
    log('\nALL NATURAL incl. zero doses. V,M, sampler scale. Only 相 intervals here. 171000 seed.')
    for u,cue in enumerate(CUES):
        rows=(d.c==u).nonzero().flatten()
        chosen=diagonal[jobs[diagonal,2]==u]; h=jobs[chosen,1]; n=len(rows)
        vals=t.zeros(n,2,5,dtype=F); vals[:,:,:2]=100*d.p[rows]; ids=t.searchsorted(rows,h.contiguous())
        assert t.equal(rows[ids],h)
        vals[ids,:,2:]=out['values'][chosen,:2,2:5]
        if not u: q=boot(vals,d.pid[rows],171000)
        for i,a in enumerate(ARMS[:2]):
            if not u: log('ALL',cue,a,'n',n,'poems',len(d.pid[rows].unique()),parts(METRICS[:5],q[:,i]))
            else: log('ALL',cue,a,'n',n,'poems',len(d.pid[rows].unique()),'Z% J% dZ dJ L',point(vals[:,i].mean(0)))

def natural(u,d,jobs,out,diag,lab,log):
    cue=CUES[u]; picked=diag[jobs[diag,2]==u]; h=jobs[picked,1]; group=d.pid[h]
    P=len(group.unique()); support=P>=64; n=len(h)
    log(f'\nHIGH {cue} n={n} poems={P} support64={support} bootstrapSeed={171010+u}')
    if not n:return 'UNDERPOWERED'
    x=out['values'][picked]; mech=out['mech'][picked]; dose=d.a[h]-C
    log(f'DOSE {cue} mean={dose.mean():.8f} median={dose.median():.8f} min={dose.min():.8f} max={dose.max():.8f} meanAct={d.a[h].mean():.8f}')
    q=boot(x,group,171010+u); mechanism=boot(mech[:,:3],group,171010+u)
    pi=t.unique(group,return_inverse=True)[1]; per=t.zeros((P,2,3),dtype=F).index_add_(0,pi,x[:,:2,2:5])/t.bincount(pi)[:,None,None]
    for i,a in enumerate(ARMS):
        z=q[:,i]
        log('HIGH',cue,a,select(METRICS[:5],z))
        if i>=2:continue
        log('DECOMP',cue,a,select(METRICS[5:11],z))
        log('RIVALS',cue,a,select(METRICS[11:],z))
        log('EQUAL_POEM',cue,a,'dZ dJ L',point(per[:,i].mean(0)))
        gain=lab.sums[u,i]/n; alt=lab.top5[u,i]
        assert err(gain[lab.zj],z[0,2:4])<1e-9
        log('TOP_PP',cue,a,' '.join(f'{lab.m.vocab[j]!r}:{gain[j]:+.7f}' for j in gain.argsort(descending=True)[:7].tolist()),'rank Z/J',*[int((gain>gain[j]).sum())+1 for j in lab.zj])
        log('TOP5_HAN frequency',cue,a,' '.join(f'{lab.m.vocab[j]}:{int(alt[j])}' for j in alt.argsort(descending=True)[:7].tolist()))
    log('MECHANISM',cue,parts(MECH[:3],mechanism))
    for yes in (False,True):
        mask=mech[:,3].bool()==yes
        log(f'COPY_AVAILABLE {cue} {yes} n={int(mask.sum())} poems={group[mask].unique().numel()}',('L V M '+point(x[mask,:2,4].mean(0))) if mask.any() else 'no observations')
    vote=q[:,:2][:,:,[M['dZ'],M['L']]]
    verdict=decision(vote,support); spec=decision(q[:,:2,M['vs5Z']],support)
    log(f'REGISTERED natural {cue} Z vs J and positive Z={verdict} Z vs top5 other Han={spec} positiveZ={decision(q[:,:2,2],support)} positiveL={decision(q[:,:2,4],support)}')
    ok=out['nd'][picked]>0; valid=picked[ok]; pp=group[ok].unique().numel(); cover=len(valid)/n
    supported=cover>=.90 and pp>=64
    log(f'DONOR {cue} matched={len(valid)}/{n} coverage={cover:.7f} poems={pp} enough={supported} bootstrapSeed={171020+u}')
    if len(valid):
        nd=out['nd'][valid]; log('DONOR_COUNTS',cue,f'min={nd.min()} max={nd.max()} avg={nd.double().mean():.6f} total={nd.sum()}')
        sel=x[ok,:2,2:5]; other=out['donor'][valid,:,:3]; wins=out['donor'][valid,:,3:]
        comp=boot(t.stack([sel,other,sel-other,wins],1),group[ok],171020+u)
        for i,a in enumerate(ARMS[:2]):
            for j,k in enumerate(['n97','others','gap','beat']):
                log('DONOR',cue,a,k,parts(CONTROL,comp[:,j,i]))
        gap=comp[:,2,:,2]; log('REGISTERED donor',cue,'L gap',decision(gap,supported),'vote+above donors',decision(t.cat((vote.flatten(1),gap),1),supported and support))
    return verdict

def grids(d,jobs,out,log):
    log('\nPAIRED SOURCE HISTORY, destination, own dose transplanted C+d vs C. Reference destination 相; differences destination minus 相.')
    r=(jobs[:,0]==0).nonzero().flatten().reshape(-1,3)
    assert (jobs[r,2]==t.arange(3)).all() and (jobs[r,1]==d.high[:,None]).all()
    for u,cue in enumerate(CUES):
        take=r[d.c[d.high]==u]
        if not len(take): continue
        h=jobs[take[:,0],1]; v=out['values'][take][:,:,:2,2:5]; group=d.pid[h]
        q=boot(t.cat([v,v[:,1:]-v[:,:1]],1),group,171030+u)
        log('SOURCE',cue,'n',len(h),'poems',len(group.unique()),'seed',171030+u)
        for k,label in enumerate([*CUES,'不-相','我-相']):
            for i,a in enumerate(ARMS[:2]): log('GRID',cue,'->',label,a,parts(CONTROL,q[:,k,i]))
    R=(jobs[:,0]==1).nonzero().flatten()
    n=len(d.triples)
    log(f'\nFULL EXCHANGE triples={n}, paired mean over three histories and three real doses per ending, seed 171040, paired comparisons.')
    if not n: return
    cells=R.reshape(n,3,3,3) # triple, history, destination, dose
    assert (jobs[cells,4]==t.arange(n)[:,None,None,None]).all()
    assert (jobs[cells,1]==t.tensor(d.triples)[:,:,None,None]).all()
    assert (jobs[cells,2]==t.arange(3)[None,None,:,None]).all()
    assert (jobs[cells,3]==t.tensor(d.triples)[:,None,None,:]).all()
    v=out['values'][cells][...,:2,2:5].mean((1,3))
    q=boot(t.cat([v,v[:,1:]-v[:,:1],v[:,1:2]-v[:,2:]],1),t.arange(n),171040)
    log('TRIPLES mean excess by source 相 不 我',point((d.a[t.tensor(d.triples)]-C).mean(0)),'grand mean %.7f'%float((d.a[t.tensor(d.triples)]-C).mean()))
    for k,cue in enumerate([*CUES,'不-相','我-相','不-我']):
        for i,a in enumerate(ARMS[:2]):log('CROSSED',cue,a,parts(CONTROL,q[:,k,i]))
        if k<3: log('REGISTERED transfer',cue,decision(q[:,k][:,:,[0,2]],n>=40))

def matched(d,jobs,out,diag,log):
    log('\nODDS-MATCHED PAIRS. Compare high to lower. Clamp [C,C+d] on each; local low [a-d,a] feasible subset. gap=high minus low. Conditional on pairs, disjoint poems per cue.')
    own=t.full((len(d.pid),),-1,dtype=t.long); own[jobs[diag,1]]=diag
    for u,cue in enumerate(CUES):
        for j,label in enumerate(['clamp','local']):
            seed=171050+u+10*j
            lo=((jobs[:,0]==2+j)&(jobs[:,2]==u)).nonzero().flatten()
            n=len(lo); log(f'ODDS {cue} {label} pairs={n} poems={2*n} support40={n>=40} seed={seed}')
            if not n: continue
            hi=own[jobs[lo,3]]; assert (hi>=0).all()
            assert t.unique(d.pid[jobs[t.cat((hi,lo)),1]]).numel()==2*n
            x,y=[out['values'][idx,:2,2:5] for idx in (hi,lo)]
            q=boot(t.stack([x,y,x-y],1),t.arange(n),seed)
            for i,a in enumerate(ARMS[:2]):
                for k,name in enumerate(['high','lower','gap']):log('ODDS',cue,label,a,name,parts(CONTROL,q[:,k,i]))
            log('REGISTERED amplification',cue,label,amplify(q[:,2,:,2],n))

def summarize(d,jobs,out,lab,log):
    log('\nEstimates: 5000 paired cluster percentile resamples. Marginal 97.5% two-sided intervals; adequacy gates 64 distinct high poems per cue, donor coverage >=90%, 40 independent matched pairs or triples. Contributors resampled; repetitions retained.')
    log('V vocabulary-only and M mixed with copying, both mask ＊ and temperature 0.85; Vraw/Mraw unmasked T=1. Stock Z=知 J=見 in %, differences high minus reduced in pp. L=change log(Z/J), nats. base=signed pp from pair change at high share; split=remaining within-pair shift. vs5: log gain minus mean of five other leading Han. Beat: fraction strictly better.')
    diag=((jobs[:,0]==0)&(jobs[:,2]==d.c[jobs[:,1]])).nonzero().flatten()
    assert t.equal(jobs[diag,1],d.high)
    handle_all(d,jobs,out,diag,log)
    votes=[natural(u,d,jobs,out,diag,lab,log) for u in range(3)]
    grids(d,jobs,out,log); matched(d,jobs,out,diag,log)
    pair=votes[1:]
    shared=('SUPPORTED' if pair==['SUPPORTED']*2 else 'REFUTED' if pair==['REFUTED']*2 else 'SPLIT' if set(pair)=={'SUPPORTED','REFUTED'} else 'UNRESOLVED')
    log('\nD171 VERDICT high natural 相',votes[0],'不',votes[1],'我',votes[2],'shared false-alarm vote',shared)
