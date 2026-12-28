"""D173-v. Compare all registered summary and cluster rows from independent query results."""
import sys
sys.dont_write_bytecode=True
from collections import Counter
import torch, math, re, gzip
from evidence import ORIG, SRC, N, T, log

def strata(d,m):
    paired=d['covered']>0;word=d['han'];many=d['followers']>=2;sg=d['anySign'];r=d['R']
    masks={'all':torch.ones_like(word),'Han':word,'sign':~word,'H':paired&word,'S':paired&~word,'uncovered':~paired,'R':r}
    assert not (r&(~many|~(paired&word))).any()
    for lb,mask in [('H',paired&word),('S',paired&~word),('Han',word),('sign',~word)]:
        for suffix,cond in [('one',~many),('multi',many),('noSigns',~sg),('signedFollower',sg),('withSigns',sg),('multi-noSigns',many&~sg)]:
            masks[lb+'-'+suffix]=mask&cond
    cmask=masks.copy()
    for cid in d['cue'][~word].unique().tolist():
        ch=m.vocab[cid];label='cue='+{' ':'␠','\n':'⏎'}.get(ch,ch)
        cmask[label]=d['cue']==cid;masks[label]=cmask[label]&paired
    return masks,cmask

def checknumbers(line,new,old):
    assert len(new)==len(old),(line,len(new),len(old))
    for i,(actual,want) in enumerate(zip(new,old)):
        if want=='nan':assert math.isnan(actual);continue
        tol=.50001*10**(-len(want.split('.')[1])) if '.' in want else 0
        assert abs(actual-float(want))<=tol,(line,i,actual,want)

def draws():
    rng=torch.Generator().manual_seed(17303)
    sample=torch.randint(N,(4096,N),generator=rng)
    return torch.zeros(sample.shape).scatter_add_(1,sample,torch.ones(sample.shape))

def compareclusters(k,d,masks,ests):
    with gzip.open(SRC/(k+'-clusters.tsv.gz'),'rt') as f:
        assert next(f).split()==['group','path','measure','arm']+['recipient_'+str(i) for i in range(N)]
        exp={}
        for line in f:
            g,path,metric,arm,*values=line.split();key=g,path,metric,arm
            assert key not in exp and len(values)==N
            exp[key]=torch.tensor(list(map(float,values)))
    counts={};cs={};mc=0.;nr=len(exp);idx=d['r']
    for key,values in exp.items():
        g,path,metric,arm=key;mask=masks[g]
        if metric=='count':
            assert arm=='all'
            sums=torch.bincount(idx[mask],minlength=N).double(); counts[g,path]=sums
        else:
            ctr=ests[g,path,metric]
            assert arm in ctr
            sums=torch.bincount(idx[mask],weights=ctr[arm][mask],minlength=N)
            cs[key]=sums
        err=float((sums-values).abs().max());mc=max(mc,err)
        assert err<=1e-9,(key,err)
    assert set(ests)=={key[:3] for key in cs}
    assert len(cs)==3*len(ests)
    log(k,'cluster rows',nr,'checked recipient cells',nr*N,'max error',mc)
    # Rebuild recipient bootstrap multiplicities in a single torch draw. Denominators vary by draw.
    weight=draws();keys=list(cs)
    values=torch.stack([cs[key] for key in keys],1)
    ns=torch.stack([counts[key[:2]] for key in keys],1)
    boot=(weight@values)/(weight@ns)
    est=values.sum(0)/ns.sum(0);pct=torch.quantile(boot,torch.tensor([.005,.995]),dim=0)
    result=torch.stack([est,pct[0],pct[1],3.418*boot.std(dim=0)],dim=1)
    assert torch.isfinite(result).all()
    return dict(zip(keys,result.tolist()))

def summary(k,d,m):
    masks,cov=strata(d,m);hit=d['on.base.hit'];pair=~masks['uncovered'];rr=d['r']
    def cnt(mask):return int(mask.sum())
    def pages(mask):return len(rr[mask].unique())
    def mean(data,mask):return float(data[mask].double().mean())
    ctr=Counter();ests={};requested={};ptrs={}
    def contrast(path,metric):
        ret={}
        for arm in ('on','off'):
            prefix=arm+'.'+path
            same=d[prefix+'.same.'+metric].double();diff=d[prefix+'.diff.'+metric].double()
            ret[arm]=same-diff if metric in ['hit','winHit','mass','jmass','next','jnext','gate'] else diff-same
        ret['interaction']=ret['off']-ret['on'];return ret
    for lineno,line in enumerate(ORIG.splitlines(),1):
        row=line.split()
        if len(row)<4 or row[1]!=k or row[0] not in ('COV','LEV','FLIP','POINT','CI') or row[2]=='stratum':continue
        kind,_,group=row[:3];ctr[kind]+=1
        if kind=='COV':
            mask=cov[group];paired=pair&mask;full=paired&(d['covered']==d['hist']);n=cnt(mask)
            fields=[int(d[key][mask].sum()) for key in ('hist','anySame','anyDiff','covered')]
            out=[n,pages(mask),cnt(mask&(d['hist']==0)),cnt(mask&~pair),cnt(paired&~full),cnt(full),cnt(paired),cnt(paired)/n,*fields,fields[-1]/fields[0],mean(hit,mask),mean(hit,mask&~pair),mean(hit,paired)]
            checknumbers(lineno,out,row[3:]);continue
        mask=masks[group];n=cnt(mask)
        if kind=='LEV':
            arm,path,which=row[4:7];prefix=arm+'.'+path+('.' if path=='base' else '.'+which+'.')
            fs='hit winHit gate mass jmass next jnext raw loss kl winSign slotVsPool'.split()
            checknumbers(lineno,[n]+[mean(d[prefix+z],mask) for z in fs],row[3:4]+row[7:]);continue
        if kind=='FLIP':
            arm,path=row[5:7];prefix=arm+'.'+path+'.'
            def ids(z):return [w+'.'+z for w in ('same','diff')]
            lead=ids('flip')+['sdFlip'];rest=lead+ids('slotFlip')+ids('idFlip')+ids('finalFlip')+['sdFinal']+ids('tv')+['sdTV']
            ends=ids('raceFlip')+['sdRace','witness']
            data=[n,pages(mask)]+[cnt(mask&d[prefix+z]) for z in lead]+[mean(d[prefix+z],mask) for z in rest]+[cnt(mask&d[prefix+z]) for z in ends]
            checknumbers(lineno,data,row[3:5]+row[7:]);continue
        path=row[3]
        if kind=='POINT':
            assert row[4]=='n' and int(row[5])==n
            for s in row[6:]:
                key,obs=s.split(':');tests=contrast(path,key)
                checknumbers(lineno,[mean(x,mask) for x in tests.values()],obs.split(','))
            continue
        assert kind=='CI';metric=row[4];key=group,path,metric
        assert key not in requested
        ests[key]=contrast(path,metric);requested[key]=(lineno,re.findall(r'-?\d+\.\d+',line.split(' ',5)[5]))
    log(k,'matched source summary rows by kind (CI pending interval check)',dict(ctr),'total',ctr.total())
    results=compareclusters(k,d,masks,ests)
    for (g,p,f),(i,old) in requested.items():
        triple=[results[g,p,f,arm] for arm in ('on','off','interaction')]
        checknumbers(i,[t for row in triple for t in row[:3]]+[row[-1] for row in triple],old)
        if (g,p,f) in [('H','joint','flip'),('H','joint','hit'),('H','joint','loss'),('H','joint','finalFlip'),('R','joint','flip'),('all','joint','flip'),('S','joint','flip'),('S','joint','hit'),('H','L0','flip'),('H','L1','flip'),('H','all','flip'),('H','all','hit')]:
            mult,digits=(1,7) if f=='loss' else (100,3)
            def form(x):return f'{x*mult:.{digits}f}'
            log(k,g,p,f,'nats' if f=='loss' else 'pp',*[f'{form(x)} [{form(lo)}, {form(hi)}] MDE {form(power)}' for x,lo,hi,power in triple])
    log(k,len(requested),'CI rows verified, ON OFF and paired OFF-ON; 99% whole-poem percentile, 4096 resamples seed 17303; 80% plug-in MDE = 3.418 x bootstrap SE')
    for g in ('all','Han','sign','H','S','R'):
        mask=masks[g];hist=int(d['hist'][mask].sum());eligible=int(d['covered'][mask].sum());n=cnt(mask)
        log(k,g,'pages',pages(mask),'coverage',f'{cnt(mask&pair)}/{n}','exposures',f'{eligible}/{hist}')
    log(k,'stock hit covered',f'{mean(hit,pair):.6f}','uncovered',f'{mean(hit,~pair):.6f}')
    uniform=float((d['match'].double()/(d['t']+1)).mean());stock=float(hit.double().mean());off=float(d['off.base.hit'].double().mean())
    log(k,'all repeat hit stock',f'{100*stock:.3f}%','off',f'{100*off:.3f}%','uniform',f'{uniform:.7f}','stock-uniform',f'{stock-uniform:.7f}','stock-off',f'{stock-off:.7f}')
    assert (d['hist']+d['self'].long()).equal(d['match'])
    log(k,'immediate repeat count',cnt(d['self']),'no strictly historical follower',cnt(d['hist']==0))
    H=masks['H'];n=cnt(H);R=masks['R']
    for a in ['on','off']:
        for mode in ['base','joint.same','joint.diff']:
            pre=a+'.'+mode+'.'
            def pct(field):return f'{mean(d[pre+field],H)*100:.3f}%'
            log(k,'H',a,mode,'hit',pct('hit'),'mass',pct('mass'),'flip',pct('flip') if mode!='base' else 'n/a','loss',f"{mean(d[pre+'loss'],H):.6f}",'gate',pct('gate'))
    for z in ('same','diff'):
        pre='on.joint.'+z+'.'
        log(k,'H ON',z,'flips',f"{cnt(d[pre+'flip']&H)}/{n}",'race flips R',cnt(d[pre+'raceFlip']&R))
        assert not (d[pre+'flip']&~pair).any()
    witness=R & d['on.base.winRace'] & (d['on.base.win']==d['on.joint.same.win']) & d['on.joint.diff.winRace'] & (d['on.base.win']!=d['on.joint.diff.win'])
    assert witness.equal(H&d['on.joint.witness'])
    stable=(d['on.base.slot']==d['on.joint.same.slot'])&(d['on.base.slot']==d['on.joint.diff.slot']);first=int(witness.nonzero()[0])
    log(k,'R first recipient t',int(rr[first]),int(d['t'][first]),'witness count',cnt(witness),'best slot unchanged in all arms',cnt(witness&stable))
    if k=='A':
        log('A H ON exploratory overlap in different-vs-stock flips for L0 and L1:',cnt(H&d['on.L0.diff.flip']&d['on.L1.diff.flip']))
        log('A H pooled ON direct same-versus-different switches vs unequal flip rates',cnt(H&d['on.joint.sdFlip']),cnt(H&d['on.joint.diff.flip'])-cnt(H&d['on.joint.same.flip']))
    return results,stock>.70 and stock-uniform>.4 and stock-off>.25,pages(H)>=1000 and pages(R)>=400

def decide(rs):
    a,c1,p1=rs['A'];b,c2,p2=rs['B'];log('stock >0.70, margins >0.40 vs uniform and >0.25 vs off:',c1,c2,'page gates H>=1000, R>=400:',p1,p2)
    def passes(g,m,arm='on',threshold=0.):
        key=g,'joint',m,arm
        return a[key][1]>threshold and b[key][0]>0
    P1=passes('H','flip',threshold=.005) and passes('R','flip')
    P2=all(passes('H','hit',arm) for arm in ('on','off','interaction'))
    P3=passes('H','loss')
    log('P1 flip, P2 hit, P3 loss',P1,P2,P3)
    assert all((c1,c2,p1,p2,P1,P2,P3))
    log('D173 independent replay SUPPORTED 3 of 3. Bank B direction only on same recipients.')
