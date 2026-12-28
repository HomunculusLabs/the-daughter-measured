"""Independent bootstrap: draw-index gather instead of multinomial counts,
percentiles from sorted order statistics; direct raw logits supplied by Bank.
"""
import sys
sys.dont_write_bytecode=True
from replay import t, log, ORIG
from itertools import combinations
from math import sqrt, floor


def bounds(series,level=95):
    x=series[1:].sort().values.tolist(); lo=(100-level)/200
    def q(p):
        f=(len(x)-1)*p; k=floor(f)
        return x[k]+(f-k)*(x[k+1]-x[k])
    return q(lo),q(1-lo)

def string(series,signed=False,level=95):
    fmt='+.3f' if signed else '.3f'
    v,lo,hi=[format(x,fmt) for x in (series[0].item(),*bounds(series,level))]
    return f'{v} [{lo}, {hi}]'

def confirm(start,*patterns):
    matches=[line for line in ORIG.splitlines() if line.startswith(start+' ')]
    assert len(matches)==1,(start,matches)
    for field in patterns: assert field in matches[0],(matches[0],field)

def inference(m,results,pred,data,primary,p):
    n=int(primary.sum()); assert n>=120
    draws=5000; seed=1091227
    picks=t.randint(0,n,(draws,n),generator=t.Generator().manual_seed(seed))
    def avg(y):
        assert y.shape==(n,)
        return t.cat([y.mean().reshape(1),y[picks].mean(dim=1)])
    # Verify controls could return either verdict with nonzero total mass.
    def vote(y):
        l,h=bounds(y); return 'SUPPORTED' if l>50 else ('REFUTED' if h<50 else 'INCONCLUSIVE')
    assert vote(avg(t.full((n,),100.,dtype=t.float64)))=='SUPPORTED'
    assert vote(avg(t.zeros(n,dtype=t.float64)))=='REFUTED'
    log('paired resamples',draws,'seed',seed,'n',n,'pointwise 95% unless marked, controls can pass or fail at 50%')
    log('prior sizing n expectation',format(14400*346/20000,'.2f'),'registered minimum',120,'binary near-half approximate pp halfwidth at actual n',f'{98/sqrt(n):.3f}')
    full=(31,45,87); units=[(v,) for v in full]; pairs=list(combinations(full,2))
    label=lambda k: ','.join(map(str,k)) if k else 'none'
    def person(d): return d[:,p].sum(1)
    summaries={}
    for mode,g in results.items():
        a=data[mode]; sums={k:avg(v) for k,v in a.items() if k not in ['d你','d我','PERSON%']}
        sums['absD']=sums['D'].abs()
        sums['cancel']=2*t.minimum(sums['intoP'],sums['outP'])
        assert t.allclose(sums['B'],sums['cancel']+sums['absD'],atol=1e-11,rtol=0)
        for k in ('P','C','B','absD','cancel','Pmin'): sums[k+'%']=100*sums[k]/sums['TV']
        sums['canB%']=100*sums['cancel']/sums['B']; sums['P-B']=sums['P']-sums['B']
        for k,y in sums.items():
            text=string(y,k in ('D','P-B'))
            # The D line has a separate 90% version as well.
            line=f'HURT {mode} {k} {text}'; assert line in ORIG.splitlines(),line
            log(line)
        equiv=string(sums['D'],True,90)
        confirm(f'HURT {mode} D 90%',equiv,'inside (-2,+2) pp True')
        l,h=bounds(sums['D'],90); assert -2<l<h<2
        log(mode,'D 90%',equiv,'inside (-2,+2) pp')
        log(mode,'within majority',vote(sums['P%']),'cancellation majority',vote(sums['canB%']))
        assert vote(sums['P%'])=='REFUTED'
        if mode=='ON': assert vote(sums['canB%'])=='INCONCLUSIVE'
        log(mode,'unrounded mean TV',sums['TV'][0].item(),'ratio-of-means',sums['P%'][0].item())
        # Independent precision stress check, not a replacement inference rule.
        loo=100*(a['P'].sum()-a['P'])/(a['TV'].sum()-a['TV'])
        jack=(((n-1)/n)*((loo-loo.mean())**2).sum()).sqrt()
        log('audit only',mode,'leave-one-poem-out share range',format(loo.min(),'.3f'),format(loo.max(),'.3f'),'jackknife SE percentage points',format(jack,'.3f'),'distance from majority in SE',format((50-sums['P%'][0])/jack,'.2f'))
        assert loo.max()<50
        x,y=a['d你'],a['d我']; opposite=x.sign()*y.sign()<0
        matched=(x.abs()+y.abs()-(x+y).abs())/2
        assert ((matched-a['P'])<1e-9).all()
        paired=avg(matched)
        matches=f'{int(opposite.sum())} of {n}'
        confirm('MATCH '+mode+' 你/我 opposite signs',matches)
        share=string(100*paired/sums['P']); fraction=string(100*paired/sums['TV'])
        confirm('MATCH '+mode+' possible',string(paired),'% of P '+share,'% of TV '+fraction)
        log(mode,'你/我 opposite',matches,'possible match',string(paired),'% of P',share,'% of TV',fraction)
        # Direct finite differences on probability vectors and scalar group totals.
        q={k:g[k][primary]*100 for k in [(),*units,*pairs,full]}; effects={}
        for k in units+pairs+[full]:
            term=sum((-1)**(len(k)-u)*q[b] for u in range(len(k)+1) for b in combinations(k,u))
            effects[k]=term
            net=avg(person(term))
            direct=avg(person(q[k])-person(q[()]))
            confirm('factor '+mode+' '+label(k),'direct '+string(direct,True),'term '+string(net,True),'abs '+string(avg(person(term).abs())),'norm '+string(avg(term.abs().sum(1)/2)))
            log('factor',mode,label(k),'signed interaction',string(net,True))
        assert (sum(effects.values())-(q[full]-q[()])).abs().max()<1e-10
        net_s=t.stack([person(effects[k]) for k in units]); mix=(net_s>0).any(0)&(net_s<0).any(0)
        for row,s in zip(net_s,[1,-1,1]): assert bounds(avg(row*s))[0]>0
        additive=net_s.sum(0); sumabs=net_s.abs().sum(0); opp=avg(sumabs)-avg(additive.abs())
        confirm('OPPOSITION '+mode+' same prefix','opposition '+string(opp),'percent '+string(100*opp/avg(sumabs)),f'opposite signs sites {int(mix.sum())} of {n}')
        log(mode,'mixed singleton signs',int(mix.sum()),'of',n,'opposition',string(opp))
        for r in full:
            for prior in q:
                if r in prior: continue
                new=tuple(sorted((*prior,r)))
                out=avg(person(q[new])-person(q[prior]))
                confirm(f'marginal {mode} {r} after {label(prior)}','D '+string(out,True))
        direct=person(q[full]-q[()]); nonadd=avg(direct-additive)
        assert bounds(nonadd)[0]>0
        confirm('ADDITIVE '+mode,'sum D '+string(avg(additive),True),'actual D '+string(avg(direct),True),'sum pair terms '+string(avg(person(sum(effects[k] for k in pairs))),True))
        confirm('NONADDITIVE '+mode+' actual','sum D '+string(nonadd,True),'mean absolute D error '+string(avg((direct-additive).abs())))
        log(mode,'sum of individual D',string(avg(additive),True),'observed minus sum',string(nonadd,True))
        raw=100*pred[mode][primary]; score=person(raw-q[()]); err=direct-score
        confirm('LOG-ADD '+mode,'predicted D '+string(avg(score),True),'(final normalization) '+string(avg(score-additive),True),'(upstream) '+string(avg(err),True),'TV to actual '+string(avg((raw-q[full]).abs().sum(1)/2)))
        log(mode,'raw joint score addition D',string(avg(score),True),'remaining after normalization',string(avg(err),True))
        sums['residual D']=nonadd; summaries[mode]=sums
    for k in ('TV','P','C','B','D','P%','cancel','canB%','residual D'):
        line='PAIRED OFF minus ON '+k+' '+string(summaries['OFF'][k]-summaries['ON'][k],True)
        assert line in ORIG.splitlines(),line
        log(line)
    log('D109 PRIMARY REFUTED. Paired bootstrap / raw-score / interaction / rank checks PASS.')
