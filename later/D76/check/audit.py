"""D76-v independent check. Run via dpy audit.py, after dpy replay.py.
Generates its own samples with regenerate.py when not present. No imports of D76's
analysis or use of D76 trace or results to fit. Numerical comparisons come last.
"""
import sys
sys.dont_write_bytecode=True
import contextlib, json, math, hashlib, re, runpy, time
from collections import defaultdict
from pathlib import Path
import regenerate as reg
from regenerate import th, check, load, rng, splits, here, original, sha
from torch.nn import functional as F
N=80
SIGNS='~。\n，？！ '
means=lambda x: x.to(th.float64).mean()

def text_features(text):
    # Count prior end positions in visible prefixes; overlaps allowed. Never use next token.
    for i in range(1,len(text)+1):
        prefix=text[:i]; current=prefix[-1]; past=prefix[:-1]
        counts=[past.count(current)]
        for k in (2,3):
            counts.append(sum(past[j-k:j]==prefix[-k:] for j in range(k,i)))
        prev=past.rfind(current)
        after={prefix[j+1] for j,y in enumerate(past) if y==current}
        yield [1.,math.log(i),math.log(i-prefix.rindex('~')),*[int(y==current) for y in SIGNS],
               *(math.log1p(v) for v in counts),0. if prev<0 else 1/(i-prev-1),math.log(1+len(after))]

def interventions(ids,raw,cues,lexsum,gen):
    # Work in unnormalized weights throughout. Store columns 1..t as 0..t-1
    # so the eligible row is a literal prefix of the predecessor sequence.
    batch,T=ids.shape
    z=th.arange(T-1); t=th.arange(T).reshape(-1,1)
    valid=(z<t)
    matches=(ids.unsqueeze(2)==ids[:,:-1].unsqueeze(1)) & valid
    k=matches.sum(-1)
    weights=raw.exp()
    assert (weights[:,:,1:][~valid.expand(batch,-1,-1)]==0).all()
    first,w=weights[:,:,0],weights[:,:,1:]
    def after(remaining):
        r=first+remaining.sum(-1)
        return r/(r+lexsum)
    out={'deleted':after(w.masked_fill(matches,0)), 'k':k}
    best=weights.argmax(-1)
    out['hit']=((best>0)&(ids.gather(1,(best-1).clamp(min=0))==ids))
    # Bound mean loss under uniform removal: (1-g)*r/(1-r) <= r,
    # where r is removed joint mass; E[r] from inclusion probability k/t.
    out['bound']=k/t.T.clamp(min=1)*w.sum(-1)/(weights.sum(-1)+lexsum)
    unif=[]; cyc=[]; shuffled=[]
    keep=z>=k.unsqueeze(-1)
    for r in range(16):
        # Same random numbers as worker, independent algorithm: sort weights by
        # eligible priorities then sum the trailing retained weights. Shift the
        # *weights* backwards instead of rotating the binary mask forwards.
        priorities=th.rand((batch,T,T),generator=gen)[:,:,1:]
        order=priorities.masked_fill(~valid,th.inf).argsort(dim=-1)
        assert ((order<t)==valid).all() and ((valid & ~keep).sum(-1)==k).all()
        unif.append(after(w.gather(-1,order)*keep))
        frac=th.rand((batch,T,1),generator=gen)
        move=1+th.floor(frac*(t-1).clamp(min=1)).long()
        backwards=(z-move)%t.clamp(min=1)
        rotated=w.gather(-1,backwards)*valid
        assert th.allclose(rotated.sum(-1),w.sum(-1))
        cyc.append(after(rotated.masked_fill(matches,0)))
        # Shuffle only exp(cue), not the other factors.
        factor=cues.exp()
        shuffled.append(after((w/factor)*factor.gather(-1,order)))
    out['unif']=th.stack(unif).mean(0)
    out['cyc']=th.stack(cyc).mean(0)
    out['shuffled']=th.stack(shuffled).mean(0)
    out['null_diff']=th.stack(unif[::2]).mean(0)-th.stack(unif[1::2]).mean(0)
    return out

def dataset(label,model):
    poems=json.loads(Path(label+'.json').read_text())
    assert len(poems)==splits[label][1] and all(len(s)==N+1 and s[0]=='~' and '＊' not in s for s in poems)
    ids=th.tensor([model.encode(s[:-1]) for s in poems])
    w=model.W
    result=defaultdict(list)
    live={}; original_scores=model._scores
    def tap(x,name,index):
        p=original_scores(x,name,index)
        if name=='pointer': live.update(h=x,p=p)
        return p
    model._scores=tap
    gen=rng(76049003)
    for part in ids.split(32):
        cache={}; model.forward(part,cache)
        p=live['p']; h=live['h']
        lexical=h@(w['output.word']+w['output.meaning']@w['descriptors'])+w['bias'][:N]
        psum=p.exp().sum(-1); vsum=lexical.exp().sum(-1)
        g=cache['copy'].sum(-1)
        reg.err('stock_group',g,psum/(psum+vsum))
        fields={'g':g,'C':psum.log(),'V':vsum.log(),'pmax':p.amax(-1),'vmax':lexical.amax(-1)}
        if label=='test':
            kl,kr=(h@w['pointer.k'].T).chunk(2,dim=-1)
            ql,qr=(h@w['pointer.q'].T).chunk(2,dim=-1)
            cues=(ql@kl[:,:-1].transpose(1,2))/math.sqrt(128)
            score0=(qr@kr.transpose(1,2))/math.sqrt(128)+F.pad(cues,(1,0))+w['position.2'][:N,:N]
            reg.err('two_halves',score0.tril(),p.tril())
            fields.update(interventions(part,p,cues,vsum,gen))
        for key,x in fields.items(): result[key].append(x)
    model._scores=original_scores
    d={key:th.cat(vals) for key,vals in result.items()}
    d['X']=th.tensor([f for s in poems for f in text_features(s[:-1])])
    d['ids']=ids;d['poems']=poems
    d['suffix']=(d['X'][:,10:13]>0).sum(-1).reshape_as(ids)
    if label=='test':assert th.equal(d['X'][:,10].expm1().round().long(),d['k'].ravel())
    print(f"stock {label}: {len(poems)} poems {ids.numel()} steps g_mean {d['g'].mean():.5f} median {d['g'].quantile(.5):.5f}",flush=True)
    return d

def fit(data):
    # Basic fits via normal equations. Fixed effects solved via Schur complement;
    # signs constant within ID can be dropped. Grand-mean fallback for unseen IDs.
    X=data['X']; y=data['g'].ravel(); ids=data['ids'].ravel()
    def fit_fixed(x):
        count=th.bincount(ids,minlength=384)
        group=th.zeros(384,x.size(1)+1)
        group.index_add_(0,ids,th.column_stack((x,y)))
        group[count==0]=group.sum(0)/len(y)
        group/=count.clamp(min=1)[:,None]
        a,b=group[:,:-1],group[:,-1]
        weighted=a.T*count
        beta=th.linalg.solve(x.T@x-weighted@a,x.T@y-weighted@b)
        return beta,b-a@beta
    def ls(x,target=y):return th.linalg.solve(x.T@x,x.T@target)
    permuted=y[th.randperm(len(y),generator=rng(76049001))]
    def max_x(d):return th.column_stack((d['X'][:,0],d['pmax'].ravel(),d['vmax'].ravel()))
    coef={'B':ls(X[:,:10]),'H':ls(X),'null':ls(X,permuted),'maxima':ls(max_x(data))}
    fixed={'B+ID':fit_fixed(X[:,1:3]),'H+ID':fit_fixed(th.cat([X[:,1:3],X[:,10:]],1))}
    print('independent H coefficients:',*(f'{x:+.9f}' for x in coef['H']))
    print('independent maxima coefficients:',*(f'{x:+.6f}' for x in coef['maxima']))
    def evaluate(d):
        x=d['X']; group=d['ids'].ravel()
        pred={'mean':y.mean().expand(len(x))}
        for name,c in coef.items():pred[name]=(max_x(d) if name=='maxima' else x[:,:len(c)])@c
        for name,(c,b) in fixed.items():
            pred[name]=(th.cat((x[:,1:3],x[:,10:]),1)[:,:len(c)]@c)+b[group]
        return {name:t.view(-1,N).clamp(0,1) for name,t in pred.items()}
    return evaluate,coef

def ci(boot):
    lo,hi=boot.quantile(th.tensor([.025,.975]))
    return f'[{lo:.4f}, {hi:.4f}]'

def diagnostics(label,d,p,resamp):
    y=d['g']; denom=y.var(correction=0);scores={}; boots={}
    if resamp is not None:
        # Explicitly index sampled poems; don't resample rows or refit.
        base=y.square().mean(1)[resamp].mean(1)-y.mean(1)[resamp].mean(1).square()
    for name,z in p.items():
        ms=(z-y).square().mean(1)
        r=scores[name]=1-ms.mean()/denom
        if resamp is not None:boots[name]=1-ms[resamp].mean(1)/base
        band=ci(boots[name]) if boots else ''
        print(f'{label} {name} R2={r:.4f} {band} MAE={(y-z).abs().mean():.4f} RMSE={ms.mean().sqrt():.4f}')
    for suffix in ['','+ID']:
        h,b='H'+suffix,'B'+suffix
        print(f'{label} {h} minus {b} delta_R2={scores[h]-scores[b]:.4f}',ci(boots[h]-boots[b]) if boots else '')
    if boots:
        assert scores['H']>=.40 and (boots['H']-boots['B']).quantile(.025)>.10 and scores['null']<.02
        print('A PASS. Clock/sign and label permutation controls both fail the compact model bar. Paired poem-bootstrap intervals, 95%, 2000 resamples.')

def shares(d,resamp):
    g,c,v=d['g'],d['C'],d['V']
    z=th.logit(g)
    reg.err('group_logit',z,c-v)
    n=th.arange(1,N+1).double().log().expand_as(c)
    components=[z,c,-v,n,c-n]
    for name,transform in [('levels',lambda x:x),('within_time',lambda x:x-x.mean(0)),('adjacent',lambda x:x[:,1:]-x[:,:-1])]:
        mat=th.stack([transform(x).ravel() for x in components])
        cov=th.cov(mat)
        raw=cov[0,1:]/cov[0,0]
        print(name,'n='+str(mat.shape[1]),'C, -V, count, score:',*(f'{s:+.4f}' for s in raw))
        assert abs(raw[0]+raw[1]-1)<1e-10
    dz,dc,dv=[transform(x) for x in components[:3]]
    def boot_avg(x):return x.mean(dim=1)[resamp].mean(dim=1)
    def share(x):return (boot_avg(x*dz)-boot_avg(x)*boot_avg(dz))/(boot_avg(dz*dz)-boot_avg(dz)**2)
    bc,bv=share(dc),share(dv)
    print(f'adjacent C={raw[0]:.4f} {ci(bc)} -V={raw[1]:.4f} {ci(bv)}')
    assert bc.quantile(.025)>.60
    print('B PASS, stored-score covariance convention only; no sign restrictions forced by algebra.')
    for ch,idx in [('~',0),('。',2)]:
        ix=d['ids'][:,1:]==idx
        print(f'into_{ch} n={ix.sum()} prev_g={g[:,:-1][ix].mean():.4f} current_g={g[:,1:][ix].mean():.4f} delta_logit={dz[ix].mean():+.4f} delta_C={dc[ix].mean():+.4f} delta_-V={dv[ix].mean():+.4f}')

def lesions(d,resamp,model):
    g,k,x,deleted,u,c=[d[key] for key in ('g','k','ids','deleted','unif','cyc')]
    has=k>0; cyclic_ok=has&(th.arange(N)>1)
    def report(name,val,mask=has):
        dist=(val*mask).sum(1)[resamp].sum(1)/mask.sum(1)[resamp].sum(1)
        print(f'{name} n={mask.sum()} mean={val[mask].mean():.4f} {ci(dist)}')
        return dist
    for name,v in [('g',g),('after_deletion',deleted),('drop',g-deleted),('uniform',g-u)]: report(name,v)
    report('cyclic',g-c,cyclic_ok);report('excess_cyclic',c-deleted,cyclic_ok)
    dist=report('excess_uniform',u-deleted)
    assert dist.quantile(.025)>.10
    print('C PASS. 16 random subsets per row. Verification-only checks:')
    report('uniform halves instead of matched vs random (null)',d['null_diff'])
    report('analytical upper bound, expected uniform drop',d['bound'])
    report('analytical lower bound, expected paired excess',g-deleted-d['bound'])
    nonsign=~th.isin(x,th.tensor(model.encode(SIGNS)))
    for label,ix in [('matched',has),('non-sign matched',has&nonsign),('~ matched',has&(x==0)),('。 matched',has&(x==2))]+[(f'longest suffix {j}',d['suffix']==j) for j in range(4)]:
        print(f"{label} n={ix.sum()} g={g[ix].mean():.4f} top={means(d['hit'][ix]):.4f} excess={(u-deleted)[ix].mean():.4f} shuffle_cue_g={d['shuffled'][ix].mean():.4f}")

def crosscheck(d,p,coefficients):
    # Compare only after the held-out statistics have been computed independently.
    print('Comparing to original artifacts:')
    origtext=(original/'output.txt').read_text()
    for key,digits in [('H',9),('maxima',6)]:
        for beta in coefficients[key]:assert f'{beta:+.{digits}f}' in origtext
    helper=runpy.run_path(str(original/'predict.py'))['estimate']
    from_helper=th.tensor([[helper(s[:i]) for i in range(1,N+1)] for s in d['poems']])
    maxdiff=(from_helper-p['H']).abs().max()
    print(f'independent fit vs original predict.py, max abs diff={maxdiff:.9g}')
    assert maxdiff<1e-7
    char=lambda s:s.replace(' ','␣').replace('\n','⏎')
    values=th.stack([d['C'],d['V'],d['g'],p['H'],d['deleted'],d['unif']],2).tolist()
    trace=(original/'trace.tsv').read_text().splitlines()
    assert len(trace)==d['ids'].numel()+1
    ks=d['k'].tolist();suffix=d['suffix'].tolist();count=0
    for i,s in enumerate(d['poems']):
        for t,cols in enumerate(values[i]):
            count+=1
            fields=[splits['test'][0]+i,t,char(s[t]),char(s[t+1]),ks[i][t],suffix[i][t],*(f'{n:.5f}' for n in cols)]
            line='\t'.join(map(str,fields))
            assert line==trace[count],(line,trace[count])
            if not i and t in (1,65): print(line)
    print(f'Trace: {count}/{len(trace)-1} whole rows exact, including sampled next, counts, suffix, C, V, g, H, matched and random deletion; sha256={sha(original/"trace.tsv")}')

def main():
    check('independent stats start')
    model=load(threads=1)
    assert th.get_num_threads()==1 and not model.embed.is_cuda and model.embed.dtype==th.float64
    assert len(model.W)==31 and model.W['bias'].unique(dim=0).size(0)==1
    print('384 vocabulary, 128 width and period, 64 per half; id 0 ~, id 1 ＊, id 2 。. 31 tensors; bias identical over 128 positions.')
    training=dataset('fit',model)
    evaluate,coef=fit(training)
    test=dataset('test',model)
    assert not set(training['poems']).intersection(test['poems'])
    resamp=th.randint(len(test['poems']),(2000,len(test['poems'])),generator=rng(76049002))
    p=evaluate(test)
    diagnostics('test',test,p,resamp)
    transport=dataset('transport',model)
    diagnostics('transport',transport,evaluate(transport),None)
    shares(test,resamp)
    lesions(test,resamp,model)
    print('max numerical differences',dict(reg.errors))
    print('Independent D76 SUPPORTED 3/3')
    crosscheck(test,p,coef)
    check('independent stats end')
    print('Independent verification PASS')

if __name__=='__main__':
    if not Path('regeneration.txt').exists() or 'Independent generation PASS' not in Path('regeneration.txt').read_text():
        with open('regeneration.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):reg.main()
    with open('independent.txt','w',buffering=1) as f,contextlib.redirect_stdout(f): main()
    print('Independent results saved in regeneration.txt and independent.txt')
