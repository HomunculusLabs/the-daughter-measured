"""Independent checks of soft tail certificates, hard tails, and power. Use dpy."""
import sys
sys.dont_write_bytecode=True
from audit import (
    torch, D, here, rep, root, getrows, join, check_integrity, cuts, data, fit, labels,
    math, re, redirect_stdout, monotonic
)
from pathlib import Path
from fractions import Fraction as F
from statistics import median
from functools import lru_cache
import random
from math import comb, prod

bar=F(1,20*96)

# Dual hypergeometric population view: randomly allocate the M flagged items,
# not the tag. Count permutations of the occupancy pattern across the strata.
@lru_cache(None)
def right(spec,needed):
    coef={0:1}
    den=1
    for n,k,m in spec:
        den*=comb(n,m)
        out={}
        for u in range(max(0,m+k-n),min(k,m)+1):
            ways=comb(k,u)*comb(n-k,m-u)
            for j,count in coef.items():out[j+u]=out.get(j+u,0)+ways*count
        coef=out
    assert sum(coef.values())==den
    return F(den-sum(w for j,w in coef.items() if j<needed),den)

def exact(groups,tag,positive):
    return right(tuple((len(b),len(tag.intersection(b)),len(positive.intersection(b))) for b in groups),len(positive&tag))

def softcert(blocks,tag,score,scale):
    # Bound the cost sum by allocating whole bins and at most one remainder per selection.
    # Two independent moduli to permit counts larger than int64. Unlike the original code,
    # no coefficient packing. This is just a table of frequencies at each attained cost.
    charges={i:scale*(1-F(score[i])) for b in blocks for i in b}
    stop=math.floor(sum(charges[i] for i in tag))
    cut=stop-len(tag)
    assert all(x>=0 for x in charges.values())
    d=prod(comb(len(b),len(tag.intersection(b))) for b in blocks)
    modulus=1<<40
    assert d<modulus*(modulus-1)
    def counts(mod):
        cells=torch.zeros(stop+1,dtype=torch.long);cells[0]=1
        for b in blocks:
            k=len(tag.intersection(b))
            if k==0: continue
            work=[cells]+[torch.zeros_like(cells) for j in range(k)]
            for taken,i in enumerate(b):
                cost=math.floor(charges[i])
                if cost>stop:continue
                for l in reversed(range(1,min(k,taken+1)+1)):
                    # Keep exact residues and drop impossible charge sums.
                    w=work[l][cost:]; w.add_(work[l-1][:stop-cost+1]); w.remainder_(mod)
            cells=work[-1]
        assert (stop+1)*mod<2**63
        return (int(cells[:max(0,cut+1)].sum())%mod,int(cells.sum())%mod)
    lo,hi=[a+modulus*((b-a)%(modulus-1)) for a,b in zip(counts(modulus),counts(modulus-1))]
    lo+=int(sum(math.floor(charges[i]) for i in tag)>cut) # observed tag is tied by definition
    assert 0<lo<=hi<=d
    return lo,hi,d

def checkbounds(g,judged,own_p,report):
    target=getrows(rep/'rederived.tsv')
    # Exact published rounding must use the worker's saved doubles. Re-evaluate separately on own scores.
    score={i:float(target[i][9]) for i in judged}
    reg=re.compile(r'exact bound peeled=(True|False) row (\d+) \[([\d.]+), ([\d.]+)\] \((\d+)\.\.(\d+) / (\d+)\) scale=(\d+)')
    certs=reg.findall(report)
    assert {(peeled,int(row)) for peeled,row,*_ in certs}=={('False',7),('False',88),('False',30),('True',88),('True',30)}
    decisions={}
    for peeled,row,l,u,x,y,n,scale in certs:
        k=int(row); pool=[set(b)-(g[7] if peeled=='True' else set()) for b in cuts(judged)]
        which=g[k]&set.union(*pool)
        lo,hi,den=softcert(pool,which,score,int(scale))
        assert (lo,hi,den)==tuple(map(int,(x,y,n)))
        tick=F(1,10**12)
        assert 0<=F(lo,den)-F(l)<tick and 0<=F(u)-F(hi,den)<tick
        print(f'Exact-bin replication peeled={peeled} row {k} [{l}, {u}] counts {lo}..{hi} / {den}')
        # Diagnostic: double bin resolution on independent dense fit. Very small numeric error
        # at 1 in a floating computation is clamped to [0,1] for forming the costs only.
        prob={i:min(1.,max(0.,float(own_p[i-2,0]))) for i in judged}
        assert max(abs(score[i]-prob[i]) for i in judged)<1e-11
        a,b,d=softcert(pool,which,prob,2*int(scale))
        assert den==d and F(l)<=F(a,d)<=F(b,d)<=F(u)
        assert (F(b,d)<bar or F(a,d)>=bar)
        decisions[peeled,k]=F(b,d)<bar
        print(f'  diagnostic own p, scale={int(scale)*2}, {a}..{b} / {d}; pass={decisions[peeled,k]}')
    assert {k for k,v in decisions.items() if v}=={('False',7),('False',88)}

def hard_and_local(v,t,g,han,judged,down,report):
    groups=cuts(judged); localgroups=cuts(han)
    rawids=[list(filter(lambda i:i in han,b)) for b in cuts(list(range(len(v))))]
    # Distances are among Han, not among raw sign IDs. Never use the focal value.
    window={i:sorted(han,key=lambda z:abs(han.index(z)-j))[1:11] for j,i in enumerate(han)}
    centers={i:median(t[z] for z in window[i]) for i in han}
    local={i for i in han if (t[i]+.5)/(centers[i]+.5)<=.75}
    print('Local flags: 376 Han, 10 nearest other Han using rank, (T+0.5)/(median+0.5)<=0.75:',len(local),join(v,local))
    for i in sorted(g[7]):
        print(f'{v[i]} T={t[i]} median={centers[i]:.1f} ratio={(t[i]+.5)/(centers[i]+.5):.4f} local={i in local}')
    assert join(v,(down-local)&g[7])=='女' and not (local-down)&g[7]
    saved=getrows(rep/'scan.tsv')
    for title,sets,flags,field in [('hard',groups,down,6),('local',localgroups,local,7),('raw-id',rawids,local,8)]:
        universe=set(sum(sets,[])); outcomes={}
        for k,tag in enumerate(g):
            members=universe & tag
            if len(members)<3:
                assert saved[k][field]==''
            else:
                outcomes[k]=exact(sets,members,flags)
                assert float(outcomes[k])==float(saved[k][field])
        best=min(outcomes,key=outcomes.get)
        win=sorted(k for k,z in outcomes.items() if z<bar)
        print(title,'tested',len(outcomes),'best',best,'pass',win)
        assert best==7 and win=={'hard':[7,88],'local':[],'raw-id':[7]}[title]
        p=outcomes[7];vals=(f'{float(p):.12f}',f'{float(p*96):.8f}')
        print(f'  row 7 {len(g[7]&flags)}/{len(g[7])} {join(v,g[7]&flags)} p={p} = {vals[0]}, adjusted p={vals[1]}')
        assert 'exact p='+vals[0]+' Bonf96='+vals[1] in report
    for omit in list('妳她姊妹女姐')+['姊妹姐','妳她']:
        gone={v.index(c) for c in omit}
        result=exact([set(b)-gone for b in groups],g[7]-gone,down-gone)
        print(f'omit {omit} p={float(result):.12f} Bonf96 pass={result<bar}')
        assert f'p={float(result):.12f}' in report and (result<bar)==(len(omit)==1)
    for name,blocks in [('primary',localgroups),('exploratory raw-ID',rawids)]:
        outcomes=control(t,han,window,g[7],blocks,name)
        for ratio,s in outcomes.items():
            assert f'synthetic keep={ratio:.2f}' in report and f'passed={s}/4000 ({100*s/4000:.3f}%)' in report
        assert outcomes[1.]<=.01*4000 and outcomes[.5]>=.8*4000

def control(t,han,ring,tag,blocks,label):
    n=4000
    rng=random.Random(6602503)
    sizes=[len(tag.intersection(b)) for b in blocks]
    fake=torch.zeros((n,len(t)),dtype=torch.bool)
    changed=torch.zeros_like(fake)
    for r in range(n):
        choices=[]
        for b,k in zip(blocks,sizes):choices.extend(rng.sample(b,k))
        fake[r,choices]=True
        changed[r,rng.sample(choices,6)]=True
    print(label,'matched pseudo-tags seed 6602503',sizes,'lesion size 6')
    result={}
    order=torch.tensor([ring[i] for i in han]); obs=torch.tensor(t,dtype=torch.long)
    for frac in (1.,.75,.5):
        y=torch.where(changed,(obs.to(D)*frac).floor().long(),obs)
        adj=y[:,order].sort(dim=2).values
        med=(adj[:,:,4]+adj[:,:,5]).to(D)*.5
        flagged=torch.zeros_like(fake)
        flagged[:,han]=(y[:,han].to(D)+.5)/(.5+med)<=.75
        hits=(fake&flagged).sum(1)
        data=torch.column_stack([flagged[:,b].sum(1) for b in blocks])
        result[frac]=sum(right(tuple((len(b),k,m) for b,k,m in zip(blocks,sizes,row)),target)<bar for row,target in zip(data.tolist(),hits.tolist()))
        print(f'  synthetic keep={frac:.2f} mean={float(hits.to(D).mean()):.4f} passed={result[frac]}/{n} ({result[frac]/n:.3%})')
    return result

def target_precision(t,lab,Q,pr):
    # Only for checking their cross-implementation rounding claim (we have already run
    # our own fit, all scans, exact tests, and controls without these modules).
    sys.path.insert(0,str(rep))
    import anchor, independent
    assert Path(anchor.__file__).parent==rep and Path(independent.__file__).parent==rep
    a,aq,ap=anchor.tensor_fit(t)
    assert a==lab and aq==Q.tolist()
    grid=independent.grid()
    u=independent.estimate(t[2:],grid,1); w=independent.estimate(t[2:],grid,2)
    dp=torch.tensor([[b.pr_low,b.pr_high,d.pr_low,d.pr_high] for b,d in zip(u,w)],dtype=D)
    assert dp.tolist()==[list(map(float,r[9:13])) for r in getrows(rep/'rederived.tsv')[2:]]
    err=(dp-torch.tensor(ap,dtype=D)).abs().max().item()
    assert f'{err:.4g}'=='7.916e-14' and float((dp-pr).abs().max())<1e-11
    print(f'Target-only routine replay for their cross-phase rounding: {pr.numel()} channel probabilities worst abs diff {err:.4g}')

def main():
    start=monotonic();print('Independent conditional tests; original bar',f'{float(bar):.12f}')
    check_integrity('START')
    m,v,t,g,han=data();Q,d=fit(t,1.);_,s=fit(t,2.);pr=torch.column_stack([d,s])
    lab=labels(Q,pr); judged=[i for i in han if lab[i]!='WIDE'];down={i for i in judged if lab[i].startswith('DEFICIT')}
    report=(rep/'output.txt').read_text()
    checkbounds(g,judged,pr,report)
    hard_and_local(v,t,g,han,judged,down,report)
    target_precision(t,lab,Q,pr)
    check_integrity('END')
    print('TAILS AND CONTROLS OK',f'{monotonic()-start:.2f}s')

if __name__=='__main__':
    with open(here/'tails.txt','w',buffering=1) as stream, redirect_stdout(stream): main()
    print('Independent certificates, hard tails and controls OK: tails.txt')
