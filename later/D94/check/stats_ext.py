"""Independent D94 held-out tests. Imported only by independent.py. No original outputs consulted by code."""
import math
from collections import Counter, defaultdict
from __main__ import (torch, F, N,P,L,M,D,V,double, within, table_per_id, interval, rng, say, pursue)

def standardized(a):
    b=a.double(); return F.normalize(b-b.mean(dim=0),dim=0)

def columns(x,y):
    # Direct, two-pass point-biserial/Pearson check on the actual examples.
    return (standardized(x)*standardized(y)).sum(0)

def bootstrap_corr(x,y,boot):
    # Sum five moments of STANDARDIZED variables in each poem, before resampling.
    x=standardized(x); y=standardized(y)
    freq=(boot+P*torch.arange(len(boot)).unsqueeze(1)).ravel().bincount(minlength=len(boot)*P).reshape(-1,P).double()
    def means(m): return freq@m.reshape(P,L,-1).mean(dim=1)/P
    u=means(x); v=means(y); exy=means(x*y)
    r=(exy-u*v)/((means(x*x)-u*u)*(means(y*y)-v*v)).sqrt()
    assert torch.isfinite(r).all()
    return r.mean(dim=-1)

def tagcheck(net,train,test,fit,ra,rt,flags,boot):
    count=Counter(train.ids.tolist()); rows=[]; modal=[]; ties=[]
    for k,card in enumerate(flags.T):
        pos=[j for j,bit in enumerate(card.tolist()) if bit]
        n=sum(count[j] for j in pos)
        if not (.005*N<=n<=.995*N and sum(count[j]>=20 for j in pos)>=3): continue
        rows.append(k); mode=max(pos,key=count.get) if all(j in count for j in pos) else max(pos,key=lambda j: count[j])
        modal.append(mode)
        if sum(count[j]==count[mode] for j in pos)>1: ties.append(k)
    say(f'T eligibility {len(rows)}/96, modal ties {ties}')
    attr=flags[:,rows]; y=attr[train.ids]; yt=attr[test.ids]
    coeffs={}; reps={}; scores={}; removed={}; picks={}
    for key,tr,te in [('learned-A',fit.z,fit.zt),('ReLU',train.re,test.re),('state-0',ra,rt)]:
        c=standardized(y).T@standardized(tr)
        choose=c.argmax(-1); picks[key]=choose
        paired=te.index_select(1,choose).double(); full=columns(paired,yt)
        coeffs[key]=full; reps[key]=bootstrap_corr(paired,yt,boot); scores[key]=full.mean().item()
        tail=[]
        for i,j in enumerate(modal):
            use=test.ids!=j
            if yt[use,i].unique().numel()!=2: tail.append(float('nan'));continue
            tail.append(columns(paired[use,i],yt[use,i]).item())
        removed[key]=tail
        say(f'T {key} train-picked mean={scores[key]:.5f} after omission={sum(tail)/len(tail):.5f} estimable={sum(math.isfinite(x) for x in tail)}')
    good=True
    for key in ('ReLU','state-0'):
        gap=scores['learned-A']-scores[key]; dr=reps['learned-A']-reps[key]
        say(f'T learned-A minus {key} {gap:+.5f}',interval(dr))
        good &= gap>=.05 and float(dr.quantile(.025))>0
    for row in [20,40]:
        j=rows.index(row); key='learned-A'
        say(f'T row {row} atom {int(picks[key][j])} r={coeffs[key][j]:.5f} without {net.vocab[modal[j]]} r={removed[key][j]:.5f}')
    # Entire card shuffled as a unit, within integer bit-length bins (zero = separate bin).
    by_size=defaultdict(list)
    for j in range(V): by_size[count[j].bit_length()].append(j)
    groups=[torch.tensor(by_size[q]) for q in sorted(by_size)]
    say('T counts per log-bin, including zero',list(map(len,groups)))
    def reduced(ids,x):
        n=ids.bincount(minlength=V).double()
        return n,table_per_id(standardized(x),ids)
    def relabel(table,stats):
        n,tot=stats; target=table-(n@table)/N
        den=(n@target.square()).sqrt()
        return (target.T@tot)/den[:,None].clamp_min(1e-12)
    f0=reduced(train.ids,fit.z); f1=reduced(test.ids,fit.zt)
    stream=rng(9490); null=[]
    for step in range(199):
        replacement=attr.clone()
        for block in groups:
            replacement[block]=attr[block[torch.randperm(block.numel(),generator=stream)]]
        train_r=relabel(replacement,f0); test_r=relabel(replacement,f1)
        winners=train_r.argmax(1)
        selected_r=test_r.gather(1,winners[:,None])
        if step==0:
            brute=standardized(replacement[train.ids]).T@standardized(fit.z)
            assert (brute-train_r).abs().max()<1e-10
        null.append(selected_r.mean())
    null=torch.stack(null); threshold=float(null.quantile(.95)); genuine=scores['learned-A']
    say(f'T shuffles mean {null.mean():.5f} p95 {threshold:.5f} maximum {null.max():.5f} >= observed {int((null>=genuine).sum())}/199')
    good &= genuine>threshold
    # Tougher sanity check: a pure token-identity bank of the same width, no dictionary fit.
    hot_ids=torch.tensor(sorted(range(V),key=lambda j:-count[j])[:M])
    hot=(train.ids[:,None]==hot_ids[None,:]).float(); single=(standardized(y).T@standardized(hot)).argmax(1)
    r=columns((test.ids[:,None]==hot_ids[single][None,:]).float(),yt)
    say(f'Stress T: top 256 frequency-only one-hot current character bank mean r={r.mean():.5f}, chosen modal labels={int((hot_ids[single]==torch.tensor(modal)).sum())}/{len(rows)}; not a primary comparison.')
    say('T independent',good)
    return good

def partial(x,ids):
    # Demean explicitly within sorted token blocks, independently on each split.
    order=ids.argsort(stable=True); grouped=x[order].double()
    for piece in torch.split(grouped,ids.bincount().tolist(),dim=0):
        if len(piece): piece.sub_(piece.mean(0,keepdim=True))
    return F.normalize(grouped,dim=0,eps=1.e-9)[order.argsort()]

def history(A,B,T,a,b,ra,rt):
    labels=['prev~','prev⏎','prev。','prev我','prev你','prev愛','prevTag5','seenBefore','immediateRepeat','pos>40']
    test_y=partial(T.h,T.ids); res={}; chosen={}; test={}
    # Selection is fit ONLY. No orienting on test.
    for key,s,tr,te in [('A',A,a.z,a.zt),('B',B,b.z,b.zt),('ReLU',A,A.re,T.re),('state-0',A,ra,rt)]:
        rx=partial(tr,s.ids).T@partial(s.h,s.ids)
        js=rx.abs().argmax(0); signs=rx.gather(0,js[None,:]).sign()
        xx=partial(te.index_select(1,js),T.ids)*signs
        test[key]=xx; res[key]=(test_y*xx).sum(0); chosen[key]=js
        say(f'C independent {key} mean={res[key].mean():.5f} at least 0.40={int((res[key]>=.4).sum())}/10')
    agree=(test['A']*test['B']).sum(0)
    # Same seeded within-ID random permutation as the anchor; no labels can leave their stratum.
    seed=rng(9491); null=[]; sorted_test=T.ids.argsort(); inverse=sorted_test.argsort()
    for r in range(199):
        keys=T.ids+torch.rand(N,dtype=double,generator=seed)
        perm=keys.argsort()[inverse]
        assert torch.equal(T.ids,T.ids[perm]); yp=test_y.index_select(0,perm)
        null.append(torch.stack([(yp*test[k]).sum(0) for k in ['A','B']]).abs().max())
    cutoff=torch.stack(null).quantile(.95)
    say(f'C max-family r p95 {cutoff:.5f}, max {max(null):.5f}')
    ok=[]
    for j,label in enumerate(labels):
        small=min(res['A'][j],res['B'][j]); success=bool(small>=.40 and small>cutoff and agree[j]>=.60)
        if success: ok.append(j)
        vals=' '.join(f'{name}={res[name][j]:.5f}' for name in res)
        say(f'C {label} {vals} AB={agree[j]:.5f} pass={success} positives={int(T.h[:,j].sum())}')
    distinct=any(chosen['A'][p]!=chosen['A'][q] and chosen['B'][p]!=chosen['B'][q] for j,p in enumerate(ok) for q in ok[j+1:])
    # Sanity checks. Current-only direction has zero residual; histories can be recovered when planted.
    negative=partial(T.ids[:,None].double(),T.ids).abs().max()
    assert negative==0
    planted=[]; probes=[0,3]
    for s in (A,B):
        mat=partial(s.h[:,probes],s.ids).T@partial(s.h,s.ids)
        indices=mat[:,probes].abs().argmax(0); assert indices.unique().numel()==2
        planted.append(partial(T.h[:,probes][:,indices],T.ids))
    pmin=min([(pred*test_y[:,probes]).sum(0).min() for pred in planted]+[(planted[0]*planted[1]).sum(0).min()])
    assert pmin>.99 and pmin>cutoff
    say(f'Stress C: current-only residual max={negative:.5f}; synthetic identity of two history targets has minimum label and mutual r={pmin:.5f} (code checks only).')
    say(f'C independent qualifying={len(ok)}/10 distinct pair={distinct}')
    return distinct

def atlas(net,A,T,a,b,flags):
    matches=[]
    for which,x,y in [('neuron',A.re,T.re),('tag',flags[A.ids],flags[T.ids]),('fitB',pursue(A.x-b.center,b.d),b.zt)]:
        pick=(standardized(a.z).T@standardized(x)).argmax(1)
        r=columns(a.zt,y[:,pick]); matches.append(r)
        say(f'Atlas {which} train-chosen test mean {r.mean():.5f}, min distance to cut {float((r-(.7 if which=="fitB" else .5)).abs().min()):.7f}')
    neuron,tag,refit=matches
    group=((neuron<.50)&(tag<.50)&(refit>=.70)).nonzero().flatten().tolist()
    # Look for boundary ties, not only selected labels. One tied example can change an all-or-nothing claim.
    eligible=0; fixed=0; joint=0; ties=[]; ambiguous=[]
    def text(ids): return Counter(net.vocab[j] for j in ids.tolist())
    for j in sorted(set(group)|{71,131,101}):
        z=a.zt[:,j].contiguous(); vals,which=z.topk(101)
        curr=text(T.ids[which[:100]]); prev=text(T.prev[which[:100]])
        if j in (71,131,101):
            say(f'Atlas atom {j} test match {refit[j]:.5f}, top 100 current {curr} previous {prev}; gap100-101={vals[99]-vals[100]:.7g}')
        if j not in group: continue
        assert vals[99]>0; eligible+=1
        one=len(curr)==1 or len(prev)==1; fixed+=int(one); joint+=int(len(curr)==1 and len(prev)==1)
        if vals[99]==vals[100]:
            ties.append(j); allcan=z>=vals[99]
            allfix=T.ids[allcan].unique().numel()==1 or T.prev[allcan].unique().numel()==1
            sure=z>vals[99]
            canfix=T.ids[sure].unique().numel()<=1 or T.prev[sure].unique().numel()<=1
            if one and not allfix or not one and canfix: ambiguous.append(j)
    say(f'Atlas independent: {len(group)}/256 qualify, either fixed {fixed}/{eligible}, both fixed {joint}, top100 boundary ties={ties}, possible ambiguity={ambiguous}')
