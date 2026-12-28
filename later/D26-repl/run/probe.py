"""Paired input tests for D26-repl. All edits use a private lookup; m.W and
both original lookup tensors remain untouched. S4/S9 call stock forward();
the shared-history panel is checked against the same forward()."""
from copy import copy
import csv
import torch as t
from sample import START

PERSON='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
PRON='我你妳'
BODY='頭心手身眼髮'
CLOSE='~。，？！\n 了嗎呢啊呀嘛吧啦麼'
LOVE=(10,11)
HURT=(31,45,87)

def glyph(c): return {'\n':'⏎',' ':'␣'}.get(c,c)

def marks(m,c):
    d=m.W['descriptors'][:96]
    # D15: off is row-constant; positive strengths vary within each row.
    return t.where(d[:,m.id[c]]>0.30)[0].tolist()

def percentile(x,level=.95):
    a=(1-level)/2
    return t.quantile(x.double(),t.tensor([a,1-a],dtype=t.float64)).tolist()

def js(a,b):
    def entropy(x): return -t.special.xlogy(x,x).sum(-1)/0.6931471805599453
    return entropy((a+b)*.5)-.5*(entropy(a)+entropy(b))

def proportions(n,seed):
    # Same site/poem in each condition in a paired bootstrap replicate.
    ix=t.randint(n,(2000,n),generator=t.Generator().manual_seed(seed))
    z=t.ones_like(ix,dtype=t.float64)
    return t.zeros_like(z).scatter_add_(1,ix,z)/n

def interval(weights,x,level=.95,digits=2):
    lo,hi=percentile(weights@x,level)
    return f'{x.mean():+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'

class Last:
    """Stock lookup except a per-row final-position input. Copy ID not edited."""
    def __init__(self, base, where, into):
        self.base,self.where,self.into=base,where,into
    def __getitem__(self,ids):
        result=self.base[ids]
        result[t.arange(ids.size(0)),self.where]=self.into
        return result

def score(m, observations, ends, final=None, split=False):
    # Buckets minimize padding; right padding cannot affect an earlier query.
    order=ends.argsort(stable=True)
    V=len(m.vocab)
    out=t.empty((len(ends),V),dtype=m.unembed.dtype)
    voc=t.empty_like(out) if split else None
    for sub in order.split(48):
        k=ends[sub]
        ids=observations[sub,:int(k.max())+1]
        mod=m
        if final is not None:
            mod=copy(m)
            mod.embed=Last(m.embed,k,final[sub])
        loc=(t.arange(len(sub)),k)
        cache={} if split else None
        probs=mod.forward(ids,cache=cache)[loc].exp()
        out[sub]=probs
        if split:
            add=t.zeros_like(probs).scatter_add_(1,ids,cache['copy'][loc])
            rest=probs-add
            assert rest.min()>-1e-14 and (rest.sum(1)>0).all()
            rest=rest.clamp_min_(0)
            voc[sub]=rest/rest.sum(dim=1,keepdim=True)
    assert (out.sum(1)-1).abs().max()<1e-12
    return (out,voc) if split else out

def site_selection(m,data,seed):
    hits=t.nonzero(data[:,2:80]==m.id['疼'])
    g=t.Generator().manual_seed(seed)
    priority=t.rand(len(hits),generator=g)
    ranked=hits[priority.argsort()]
    taken={}
    for poem,k in ranked.tolist():
        if len(taken)==300: break
        taken.setdefault(poem,k+2)
    return t.tensor(list(taken)),t.tensor(list(taken.values()))

def probes(m,data,arm,log):
    seed=20261224 if arm=='anchor' else 172603
    pid,end=site_selection(m,data,seed)
    n=len(pid); ids=data[pid]; rid=t.arange(n)
    assert n==len(pid.unique()) and (ids[rid,end]==m.id['疼']).all() and end.min()>=2 and end.max()<=79
    pers=m.encode(PERSON); close=m.encode(CLOSE)
    def person(p): return p[:,pers].sum(1)
    log('S4/S9',n,'distinct poem sites, seed',seed,'T=1 raw, pointer included, unknown unmasked')
    W=proportions(n,seed+99)
    # S4, replace just predecessor and focus in each history.
    drops=[]; bk=[]; raws={}
    for c in '疼愛':
        per={}
        for f in PRON+BODY:
            tw=ids.clone()
            tw[rid,end-1]=m.id[f]; tw[rid,end]=m.id[c]
            p=score(m,tw,end)
            raw=person(p)
            per[f]=raw; raws[f+c]=raw
            log('  S4',f+c,'PERSON',f'{raw.mean():.2%}', '你',f"{p[:,m.id['你']].mean():.2%}", 'CLOSE',f'{p[:,close].sum(1).mean():.2%}')
        def average(chars): return t.stack([per[f] for f in chars]).mean(0)
        bottom=average(PRON); top=average(BODY.replace('心',''))
        drops.append(float(top.mean()/bottom.mean()))
        bk.append((W@top)/(W@bottom))
    rel=drops[0]/drops[1]; relci=percentile(bk[0]/bk[1]); upper=relci[1]
    switch=drops[0]<=.50 and rel<=.75 and upper<1.
    log('S4 body (no 心) / pronoun PERSON ratios; 95% paired bootstrap')
    for name,val,b in zip(('疼','愛','疼/愛'),drops+[rel],bk+[bk[0]/bk[1]]):
        lo,hi=percentile(b)
        log(' ',name,f'{val:.2f}',f'({val:.4f}) [{lo:.4f}, {hi:.4f}]')
    log('S4 switch',switch,'bars 0.50 0.75 1')
    # S9, privately reconstruct all occurrences of 疼 as a single modified lookup.
    j=m.id['疼']; D=m.W['descriptors']; own=m.W['input.word'][:,j]
    active=marks(m,'疼')
    def variant(off,remove=False):
        card=D[:,j].clone()
        for r in off:
            assert r in active
            card[r]=D[r].min()
        row=m.W['input.meaning'].mv(card)
        if not remove: row=row+own
        mod=copy(m); mod.embed=m.embed.clone()
        mod.embed[j]=row
        return score(mod,ids,end)
    base=score(m,ids,end)
    recovered=variant(())
    error=float((base-recovered).abs().max())
    log('gate rebuild vs stock 疼 max abs probability',f'{error:.10g}','PASS' if error<1e-12 else 'FAIL')
    assert error<1e-12
    log('S9 input-only. PERSON next, 你 next, delta PERSON pp (paired 95% CI, 90% CI), mean TV in pp (95% CI)')
    log(' stock',f"{person(base).mean():.1%} {base[:,m.id['你']].mean():.1%}")
    deltas={}; tvs={}
    for name,off in [('LOVE',LOVE),('HURT',HURT),('OWN',()),('ALL',active)]+[(f'tag{r}',[r]) for r in active]:
        p=variant(off,remove=name=='OWN')
        delta=100*(person(p)-person(base))
        tv=50*(p-base).abs().sum(1)
        deltas[name]=delta; tvs[name]=tv
        log(' ',name,','.join(map(str,off)) or 'input.word',f"{person(p).mean():.1%} {p[:,m.id['你']].mean():.1%}",
            'delta',f'{delta.mean():+.1f}', '95%',interval(W,delta),'90%',interval(W,delta,.90),'TV',interval(W,tv))
    gap=deltas['LOVE']-deltas['HURT']
    log('S9 LOVE - HURT delta pp, 95%',interval(W,gap),f'({gap.mean():+.1f})')
    lo,hi=percentile(W@deltas['HURT'],.90)
    keep=(n>=200 and float(deltas['LOVE'].mean()) < -5.0 and float(deltas['OWN'].mean()) < -5.0 and
          percentile(W@gap)[1]<0 and lo>-2 and hi<2)
    log('S9 criteria',keep, 'margin HURT (-2,+2) pp; cost LOVE and OWN >5 pp')
    # Register the actual selected site and per-site paired effects for audit.
    with open(arm+'-sites.tsv','w',encoding='utf8') as fp:
        table=csv.writer(fp,delimiter='\t',lineterminator='\n')
        table.writerow(['seed','position','stock_person']+list(raws)+['pp_'+s for s in deltas]+['tv_pp_'+s for s in tvs])
        for row in zip((pid+START[arm]).tolist(),end.tolist(),person(base).tolist(),*[x.tolist() for x in [*raws.values(),*deltas.values(),*tvs.values()]]):
            table.writerow(row)
    vals={'S4':tuple(f'{v:.2f}' for v in drops), 'S9':(f'{person(base).mean():.1%}',)+tuple(f'{deltas[k].mean():+.1f}' for k in ('LOVE','HURT','OWN'))}
    return vals,not switch,keep

def challenge(m,data,log):
    """Common pages, fixed in advance. The special embedding only affects the
    final token, even if the very same character occurs earlier in its page."""
    n=512
    row=t.arange(n); ends=row%64+1
    base=data[:n,:65]
    pers=m.encode(PERSON); out=t.ones(len(m.vocab),dtype=t.bool); out[pers]=False
    W=proportions(n,17260333)
    def pages(c):
        x=base.clone(); x[row,ends]=m.id[c]
        return x
    def nonperson(v):
        mass=v[:,out]
        return mass/mass.sum(1,keepdim=True)
    def metrics(p,v):
        return {'person':p[:,pers].sum(1), 'full':js(p,af), 'vocab':js(v,av), 'outside':js(nonperson(v),an)}
    # Column order independent of empirical output.
    from panel import panel
    from sample import sha
    log('panel.py SHA256',sha('panel.py'),'ADDENDUM.md SHA256',sha('ADDENDUM.md'))
    D=m.W['descriptors'][:96]
    mid=(D.amax(1)+D.amin(1))/2
    previous=lambda c:t.where(D[:,m.id[c]]>mid)[0].tolist()
    assert t.equal(D>0.30,D>D.amin(dim=1,keepdim=True))
    assert marks(m,'疼')==previous('疼')==[10,11,31,45,79,87]
    assert marks(m,'愛')==[9,10,11,79,80,81,83,86,90,94]
    log('CORRECTION to auxiliary anchor ON listing: row midpoint undercounts 愛.',previous('愛'),'-> D15 >0.30',marks(m,'愛'))
    log('ON agrees with > row minimum across entire table:',int((D>0.30).sum()),'positive; 疼 unchanged',marks(m,'疼'))
    symbols=[c for c in m.vocab if 79 in marks(m,c)]
    test=[c for c in symbols if c!='愛']
    unrelated=[c for c in symbols if not set(LOVE).intersection(marks(m,c))]
    assert '愛' in symbols and '疼' in test and unrelated
    log('CHALLENGE: same',n,'histories, cyclic positions 1..64; row 79',len(symbols),''.join(symbols))
    log('no 10/11 controls: ',len(unrelated),''.join(unrelated))
    full,vocabulary,vec,tok=panel(m,base,ends,symbols)
    # All alternatives on several pages, including first and longest, via stock.
    ii=t.tensor([0,9,18,32,54,63,511]); sample=ii.repeat_interleave(len(tok))
    ix=t.arange(len(tok)).repeat(len(ii))
    testids=base[sample].clone()
    testids[t.arange(len(ix)),ends[sample]]=tok[ix]
    sf,sv=score(m,testids,ends[sample],final=vec[ix],split=True)
    lerr=float((sf.log()-full[sample,ix].log()).abs().max())
    verr=float((sv-vocabulary[sample,ix]).abs().max())
    log('shared-history vs stock gates',len(ix),'queries; max full logp abs',f'{lerr:.10g}','max vocab prob abs',f'{verr:.10g}')
    assert lerr<1e-10 and verr<1e-12
    af,av=full[:,symbols.index('愛')],vocabulary[:,symbols.index('愛')]
    an=nonperson(av)
    obs={'愛':metrics(af,av)}
    for c in test:
        cf,cv=full[:,symbols.index(c)],vocabulary[:,symbols.index(c)]
        obs[c]=metrics(cf,cv)
        if c=='疼': true_full,true_v=cf,cv
    def mean(c,key): return float(obs[c][key].mean())
    clearing=[c for c in unrelated if mean(c,'person')>=2/3]
    log('PERSON next: 疼',f"{mean('疼','person'):.2%}", '愛',f"{mean('愛','person'):.2%}",'unrelated >=2/3',f'{len(clearing)}/{len(unrelated)}',''.join(clearing) or 'none')
    def compare(key):
        order=sorted(test,key=lambda c:mean(c,key)); rank=order.index('疼')+1
        by=sorted(unrelated,key=lambda c:mean(c,key)); best=by[0]
        gap=obs['疼'][key]-obs[best][key]
        log(key,'疼 rank',f'{rank}/{len(test)}', 'JS bits',f"{mean('疼',key):.6f}",'top 5%',rank<=.05*len(test), 'leaders', ' '.join(f'{c}:{mean(c,key):.6f}' for c in order[:6]))
        log('  no-love-tag range',f'{mean(best,key):.6f}..{mean(by[-1],key):.6f}', '疼 minus best',best,'95% (selected, descriptive)',interval(W,gap,digits=6))
        return {c:i for i,c in enumerate(order,1)}
    ranks={k:compare(k) for k in ('full','vocab','outside')}
    # Remove the trained component, or replace with another tag-79 vector at
    # original norm. Scores are compared to stock 愛 on precisely the same pages.
    effects={}
    for d,donor in enumerate(test+['zero'],start=len(symbols)):
        mix,v=full[:,d],vocabulary[:,d]
        effects[donor]=js(v,av)
        if donor=='疼':
            err=max(float((mix-true_full).abs().max()),float((v-true_v).abs().max()))
            log('final-only self vs stock full/vocab max abs',f'{err:.10g}')
            assert err<1e-12
    def value(c): return float(effects[c].mean())
    alt=sorted(test,key=value); rank=alt.index('疼')+1
    log('OWN donor rank',f'{rank}/{len(test)}','JS bits',f"{value('疼'):.6f}", 'zero',f"{value('zero'):.6f}",
        'pass',rank<=len(alt)*.05 and value('疼')<value('zero'), 'leaders', ' '.join(f'{c}:{value(c):.6f}' for c in alt[:6]))
    log('  true minus zero JS bits 95%',interval(W,effects['疼']-effects['zero'],digits=6))
    log('  true minus best other (selected)',next(c for c in alt if c!='疼'),interval(W,effects['疼']-effects[next(c for c in alt if c!='疼')],digits=6))
    with open('challenge.tsv','w',encoding='utf8') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n')
        w.writerow(['token','no_love','person','js_full','js_vocab','js_outside','rank_full','rank_vocab','rank_outside','own_js','own_rank'])
        for c in symbols:
            w.writerow([c,int(c in unrelated)]+[mean(c,k) for k in ('person','full','vocab','outside')]+[ranks[k].get(c,'') for k in ranks]+([value(c),alt.index(c)+1] if c!='愛' else ['','']))
        w.writerow(['zero']+['']*8+[value('zero'),''])
    with open('challenge-sites.tsv','w',encoding='utf8') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n')
        w.writerow(['seed','pos','token','person','js_full','js_vocab','js_outside','own_js'])
        for c in symbols:
            for i in range(n):
                w.writerow([START['fresh']+i,int(ends[i]),c]+[float(obs[c][k][i]) for k in ('person','full','vocab','outside')]+[float(effects[c][i]) if c in effects else ''])
    log('CHALLENGE tables challenge.tsv challenge-sites.tsv; figures apply only to this family and these comparisons')
