"""Phase 1 only: reproduce the old numerical protocol and shuffle schedule.

Read the relevant method of D66 to resolve grid/prior, doubled variance,
leave-out gap totals, eligible eighths, and RNG consumption. No execution
of the old file. Source alphabet.tsv is a comparison target only.
"""
import math
import csv
import torch


def tensor_fit(t):
    s = [float(n) for n in range(1,101)]
    while s[-1] < 20_000:
        s += [s[-1]*1.01]
    x = torch.tensor(s,dtype=torch.double)
    prior = x.reciprocal().clamp_min(.01)
    y = torch.tensor(t[2:],dtype=x.dtype).view(1,-1,1)
    var = (.0575*x+(.0522*x).square()) * x.new_tensor([1.,2.]).view(-1,1,1)
    a = (x-y)/(2*var).sqrt()
    b = .5/(2*var).sqrt()
    normal = (torch.erfc(a-b)-torch.erfc(a+b))*(.5*(1-.123-.014))
    rare = (x>y)*(.123/x)
    extra = ((y>x)&(y<=2*x))*(.014/x)
    mix = normal + rare + extra
    # The two variance settings travel together, and we use the same
    # forward operator in reverse with a reversed state ordering.
    def before(sites):
        p = torch.ones_like(sites[0])
        all_in = []
        for obs in sites:
            all_in.append(p)
            cum = torch.cumsum(p * obs,dim=-1)
            p = cum / cum[:,-1:]
        return torch.stack(all_in)
    terms = (mix*prior).transpose(0,1)
    future = before(terms.flip(0)).flip(0)
    past = before(terms.flip(2)).flip(2)
    brackets = (future*past).transpose(0,1)*prior
    evidence = mix * brackets
    d = evidence.sum(-1)
    probs = torch.cat([((brackets * c).sum(-1)/d) for c in (rare,extra)],dim=0)[[0,2,1,3]].T
    def quantiles(a):
        cdf = a.cumsum(1)
        return torch.stack([x[(cdf < q*cdf[:,-1:]).sum(1)] for q in (.5,.05,.95)],1)
    levels = torch.cat([quantiles(evidence[0]),quantiles(brackets[0])],dim=1)
    labels = ['NONE','NONE']
    for (_,_,_,_,left,right),(d,e,ds,es) in zip(levels.tolist(),probs.tolist()):
        if right/left>1.5:
            lab = 'WIDE'
        elif max(d,e)>=.9:
            a,b = ('DEFICIT',ds) if d>e else ('EXCESS',es)
            lab = a+(' solid' if b>=.9 else ' likely')
        elif max(d,e)>=.5:
            lab = 'deficit?' if d>e else 'excess?'
        else:
            lab = 'in line'
        labels.append(lab)
    return labels, levels.tolist(), probs.tolist()


def shuffle_stream(pool, tags, labels, probs):
    # gen(10) in the old run. Before each scan came two kinds of word
    # tests: one ranking per occupied eighth, then a 29-way gap ranking
    # on the deficit side only (too few excess word pairs for that step).
    samples = 20000
    seed = 20261225*1000+10
    rng = torch.Generator().manual_seed(seed)
    def keys(n):
        return torch.rand((samples,n),generator=rng,dtype=torch.float32)
    cuts = [round(k*len(pool)/8) for k in range(9)]
    blocks = [pool[a:b] for a,b in zip(cuts,cuts[1:])]
    print('D66 seed 20261225; shuffle stream',seed,'eligible Han',len(pool),'eighths',list(map(len,blocks)))
    scans = {}
    for col,name in enumerate(('DEFICIT','EXCESS')):
        called = [i for i in pool if labels[i].startswith(name)]
        for block in blocks:
            if any(i in called for i in block):
                keys(len(block))
        if col==0:
            keys(len(called))
        alive = set(pool)
        for step in range(1,8):
            ordered = sorted(alive)
            vals = torch.tensor([probs[i-2][col] for i in ordered],dtype=torch.float64)
            rows = [r for r,b in enumerate(tags) if len(alive & b)>=3]
            w = torch.tensor([[int(i in tags[r]) for r in rows] for i in ordered],dtype=torch.float64)
            n = w.sum(0)
            observed = (vals @ w)/n
            # Consume the keys one stratum at a time as D66 did. No
            # re-bucketing when members of a row are taken out.
            permuted = []
            base = 0
            for block in blocks:
                m = len(alive.intersection(block))
                if m:
                    permuted.append(vals[base:base+m][keys(m).argsort(dim=1)])
                base += m
            tails = (((torch.cat(permuted,1)@w)/n)>=observed-1e-12).sum(0)
            p = (tails.float()+1)/(samples+1)
            scan = {r:(float(p[j]),int(tails[j]),float(observed[j])) for j,r in enumerate(rows)}
            scans[name,step] = scan
            best = sorted(rows,key=lambda r:(scan[r][0], -scan[r][2], r))
            passes = [r for r in best if scan[r][0]<.05/96]
            print(f'anchor {name} step {step}, nrows={len(rows)} passes={passes}')
            for r in best[:4]:
                pv,count,mean = scan[r]
                print(f'  row {r} size={len(alive & tags[r])} mean={mean:.3f} tail={count}/{samples} p={pv:.5f}')
            if not passes:
                break
            alive -= tags[passes[0]]
    return scans


def display(c):
    return {'\n':'⏎',' ':'␣'}.get(c,c)


def run(model, original):
    v = list(model.vocab)
    w = model.W['bias']
    assert torch.equal(w,w[:1].expand_as(w))
    t = ((w[0].exp()*57714/384).round().long()-1).tolist()
    assert sum(t)==57330 and t[0]==1689 and t[v.index('貓')]==t[v.index('幸')]==0
    d = model.W['descriptors'][:96]
    tags = [set(torch.where(row>row.min()+.1)[0].tolist()) for row in d]
    han = [i for i,c in enumerate(v) if 0x3400<=ord(c)<=0x9fff]
    labels, levels, probs = tensor_fit(t)
    print('phase 1 from weights: entries',len(t),'sum',sum(t),'~',t[0],'零',''.join(c for c,x in zip(v,t) if x==0))
    pool = [i for i in han if labels[i]!='WIDE']
    scans = shuffle_stream(pool,tags,labels,probs)
    missing = []
    with original.open(encoding='utf-8') as f:
        ref = list(csv.reader(f,delimiter='\t'))[1:]
    assert len(ref)==len(v)
    for i,(c,y,row,lbl) in enumerate(zip(v,t,ref,labels)):
        tab = [str(i+1),display(c),str(y)]
        if i<2:
            tab += ['']*10
        else:
            tab += [format(a,'.4g') for a in levels[i-2]] + [format(a,'.4f') for a in probs[i-2]]
        tab += [lbl, ','.join(str(r) for r,group in enumerate(tags) if i in group)]
        if tab != row[:14]+[row[15]]:
            missing.append((i,tab,row))
    print(f'D66 alphabet.tsv (all fields except phrase): {len(v)-len(missing)}/{len(v)} identical at printed precision; first mismatches={missing[:2]}')
    return v,t,tags,labels,levels,probs,scans,missing
