"""D120 summary from sufficient statistics. All scored mass differences in pp.
Every numerator is summed over each page pair. For label randomization the
same numerator is summed instead over each vocabulary dyad. Normalizers are
invariant to all output-label flips.
"""
import torch as t

STRATA=['all','interior','end','strict']
TAGS=['tag%02d'%k for k in range(24)]
MAIN=['off','old','sound','final','rest','han','tags','mean24']
DEN={'D73':'n','bal':'valid','nat':'valid','twins':'exact'}

def gen(k): return t.Generator().manual_seed(k)

def summarize(c,v):
    n=len(c['all.n']); k=len(v['all.valid']); assert (n,k)==(768,56)
    assert c['all.n'].sum()==1536*(80-12)
    print('D120 fresh counts: poems',2*n,'disjoint page pairs',n,'queries',int(c['all.n'].sum()),'vocabulary pairs',k)
    print('Stock mixed mass still eligible %.5f%%'%(100*c['mass'].sum()/c['all.n'].sum()))
    for g in STRATA:
        def num(key): return int(c[g+'.'+key].sum())
        print('COVERAGE',g,'slots',num('n'),'with dyads',num('slots_any'),'dyad-slots',num('valid'),'nonzero x',num('active'),'identical-tag dyad-slots',num('exact'),'nonzero x twins',num('exactactive'),'mean unseen mass retained %.5f%%'%(100*c[g+'.support'].sum()/num('n')))
        print('EFFECTIVE',g,'vocabulary dyads ever informative',int((v[g+'.active']>0).sum()),'twins',int((v[g+'.exactactive']>0).sum()),'clusters with eligible dyads',int((c[g+'.valid']>0).sum()))
        for typ in DEN:
            key=g+'.'+typ+'.'
            for s in ([c] if typ=='D73' else [c,v]):
                s[key+'mean24']=t.stack([s[key+name] for name in TAGS]).mean(0)
    draws=t.randint(n,(2000,n),generator=gen(1202704)); w=t.zeros((2000,n)).scatter_add_(1,draws,t.ones((2000,n)))
    flips=t.randint(2,(9999,k),generator=gen(1202703)).double()*2-1
    print('CLUSTER 95% percentile CIs, 2000 page-pair resamples seed 1202704. LABEL 9999 paired permutations seed 1202703 plus observed, exact perm mean 0; one-sided p.')
    print('D73 = original unseen mass signed advantage. bal = within-dyad stock 50:50. nat = unweighted within-dyad stock probabilities. twins = bal, exact tags only.')
    print('off = whole head; old = all older writes; sound=96..127; final=96..114; rest=115..127; han=sound at non-sign sources; tags=0..95 equal norm; mean24 = equal-norm subsets mean.')
    print('All effect rows are pp stock minus cut unless labeled stock/exclusive. Separate denominators; no additive interpretation.')
    keys=list(c.keys()); raw=t.stack(list(c.values()),1)
    sums=t.cat([raw.sum(0,keepdim=True),w@raw],0)
    assert t.isfinite(sums).all(); totals=dict(zip(keys,sums.T)); metrics={}; report={}; pv={}
    q=t.tensor([.025,.975]); qs=t.tensor([.025,.5,.95,.975])
    def interval(key,val,show=True,perm=None):
        est=val[0].item(); lo,hi=val[1:].quantile(q).tolist(); metrics[key]=val; report[key]=(est,lo,hi)
        assert t.isfinite(val).all()
        extra=''
        if perm is not None:
            null=flips@perm
            assert abs(float(perm.sum())-est)<1e-10
            p=(int((null>=est-1e-12).sum())+1)/10000; pv[key]=p
            extra=' p=%.4f null95=%+.5f'%(p,null.quantile(.95))
        if show: print('%-33s %+.5f [%+.5f, %+.5f]'%(key,est,lo,hi)+extra)
        return est,lo,hi
    def ratio(key,den): return 100*totals[key]/totals[den]
    for g in STRATA:
        pref=g+'.'
        for desc in ['stock','exclusive']: interval(pref+desc,ratio(pref+desc,pref+'n'))
        for typ,den in DEN.items():
            for lab in MAIN+TAGS:
                key=pref+typ+'.'+lab; dkey=pref+den
                val=ratio(key,dkey); perm=None if typ=='D73' or lab in TAGS else 100*v[key]/totals[dkey][0]
                interval(key,val,lab in MAIN,perm)
                if typ=='D73' and lab=='off': interval(g+'.headless',metrics[g+'.stock']-val)
            base=pref+typ+'.'; ctl=t.tensor([report[base+name][0] for name in TAGS]); beaten=int((ctl<report[base+'sound'][0]).sum())
            print('TAG RANGE',g,typ,'min=%+.5f median=%+.5f max=%+.5f sound greater %d/24'%(ctl.min(),ctl.quantile(.5),ctl.max(),beaten))
            for tag in ['tags','mean24']:
                interval(base+'sound-'+tag,metrics[base+'sound']-metrics[base+tag])
    for typ in DEN:
        for lab in MAIN:
            name=typ+'.'+lab
            interval('interior-end.'+name,metrics['interior.'+name]-metrics['end.'+name])
    print('Per-control interior estimates, equal norm')
    for lab in TAGS: print(lab,*['%s=%+.5f'%(typ,report['interior.'+typ+'.'+lab][0]) for typ in DEN])
    for g in STRATA:
        for lab in ['off','old','sound','final']:
            key=g+'.bal.'+lab; num=v[key]; den=v[g+'.valid']; remove=100*(num.sum()-num)/(den.sum()-den)
            print('LOO',key,'range [%+.5f, %+.5f] positive dyads %d/%d'%(remove.min(),remove.max(),(num>0).sum(),(den>0).sum()))
    print('D73 whole-head positive page pairs %d/%d'%((c['all.D73.off']>0).sum(),n))
    for lab in ('off','old','sound','final'):
        key='interior.bal.'+lab; print(key,'positive page pairs %d/%d'%((c[key]>0).sum(),n))
    # Sensitivity to a preregistered, known output perturbation. A label swap
    # changes x to -x and inverse-balanced displacement scores are odd in d.
    d=totals['interior.valid'][0]; inj='interior.injected'
    interval(inj,ratio(inj,'interior.valid'),True,100*v[inj]/d)
    signal=100*v['interior.bal.sound']/d
    print('Measured interior.bal.sound permutation quantiles 2.5,50,95,97.5%%',*[f'{r:+.5f}' for r in (flips@signal).quantile(qs).tolist()])
    # Independent targets, same reference bank in every rank test.
    target=t.randint(2,(500,k),generator=gen(1202705)).double()*2-1
    def fire(rows):
        p=(1+(flips@rows.T>=rows.sum(-1)[None,:]-1e-12).sum(0))/10000
        return int((p<=.05).sum())
    clean=target*signal
    plant=100*t.where(target>0,v['interior.plus'],v['interior.minus'])/d
    assert (plant.sum(-1)>clean.sum(-1)).all()
    print('Calibration 500 independent sign targets seed 1202705: p<=0.05 under shuffled sound %d/500 with injected +0.02*x log odds %d/500'%(fire(clean),fire(plant)))
    def passed(s): return report[s][1]>0 and pv[s]<=.05
    A=report['all.D73.off'][0]>=.24 and report['all.D73.off'][1]>0
    B=passed('interior.bal.off') and passed('interior.bal.old')
    base='interior.bal.'; raw_ok=report['interior.D73.sound'][1]>0; sound_ok=passed(base+'sound'); final_ok=passed(base+'final')
    comparison=[report[base+'sound-'+tag][1]>0 for tag in ['tags','mean24']]
    beats=sum(report[base+'sound'][0]>report[base+x][0] for x in TAGS)
    C=raw_ok and sound_ok and final_ok and all(comparison) and beats>=23
    print('A floor 0.24 pp, B matched interior head and old p<=0.05 & positive lower CI, C matched interior sound and finals vs norm controls including >=23/24')
    print('GATE A',A,'B',B,'C',C,'C detail: raw',raw_ok,'sound',sound_ok,'final',final_ok,'vs tags+mean',comparison,'beat',beats,'of 24')
    print('VERDICT D120',('NO SUPPORT','PARTIAL','PARTIAL','SUPPORTED')[sum([A,B,C])],'%d/3'%sum([A,B,C]))
