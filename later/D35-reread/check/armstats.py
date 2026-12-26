"""Rebuild all arm and theme outcomes, joint Monte Carlo replay, analytic checks."""
from collections import Counter,defaultdict
from itertools import chain
import math
import torch
from metrics import N,quantiles
from sources import LET,LAB,SETS,ORIG,OUT,row

def as_tuple(t,r):
    # old good, new good, intersection, new grade with old tags; old/new ready, filled, old/new fits
    if r is None:return (0,)*9
    old,new=r.old[0]==2,r.new[0]==2
    ft=t!='-' and t in r.old[1]; fn=t!='-' and t in r.new[1]
    a,b=old and ft,new and fn
    return tuple(map(int,(a,b,a and b,new and ft,old,new,True,ft,fn)))

def audit_arms(arms):
    m={}; bytheme=defaultdict(list)
    for a,group in arms.items():
        cols=[]
        for t,items in group.items():
            mat=torch.tensor([as_tuple(t,r) for r in items],dtype=torch.float64)
            cols.append(mat)
            if t!='-':
                k=mat.sum(0).int().tolist();bytheme[t].append('/'.join(map(str,k[:3]))+('*' if k[1]<10 else ''))
                for i in [0,1,2]:assert k[i]<=len(items)
            for w in LET:
                if t==next(iter(group)) and w not in group:bytheme[w].append('-')
        m[a]=cols
        agg=torch.cat(cols);n=len(agg)
        u,v,both,mix,r0,r1,fill,t0,t1=map(int,agg.sum(0))
        line=row(OUT,a+' filled ')
        assert f'filled {fill}/{n}' in line and f'old ready={r0}/{fill}' in line and f'new ready={r1}/{fill}' in line
        orig=row(ORIG,'  '+a+', ')
        assert f'{fill} of {n}' in orig and f'{r0} of {fill}' in orig
        print(line)
        if a=='BOOK':
            assert f'both ready {int(agg[:,4]@agg[:,5])}' in line
        else:
            assert f'{u} of {n}' in orig
            assert f'old ready={r0}/{fill} fit={t0}/{fill} good={u}/{n}' in line
            assert f'new ready={r1}/{fill} fit={t1}/{fill} good={v}/{n}' in line
            assert f'both good={both}/{n} old-only={u-both} new-only={v-both}' in line
            for q,who in enumerate(['old','new']):
                failed=agg[(agg[:,q]==1)&(agg[:,1-q]==0)]
                hits=Counter((int(x[5-q]),int(x[8-q])) for x in failed)
                chk=f'{who}-only failure on other read: ready only {hits[0,1]} theme only {hits[1,0]} both {hits[0,0]}'
                assert chk in OUT.split(line+'\n')[1].split('\n',2)[q]
    for t in LET:
        line=next(s for s in OUT.splitlines() if s.startswith(f'{LAB[t]:15} '))
        assert line[len(LAB[t]):].split()==bytheme[t],(line,bytheme[t]);print(line)
    for a,s in [('OFF','R2'),('ON','R1')]:
        m[a+'11']=m[a+'6']+m[a+'5'];m[a+'pool']=m[a+'11']+m[s]
    return m

# Generate per-stratum multinomial frequencies and apply by matrix multiplication to all outcomes.
weights={}
def matrices(sizes):
    if sizes not in weights:
        g=torch.Generator().manual_seed(0); mats=[]
        for n in sizes:
            idx=torch.randint(n,(N*n,),generator=g).reshape(N,n)
            h=torch.zeros(N,n,dtype=torch.float64)
            h.scatter_add_(1,idx,torch.ones_like(h));mats.append(h)
        weights[sizes]=mats
    return weights[sizes]

def bootstrap(A,B):
    mats=iter(matrices(tuple(map(len,A+B))))
    def frac(z):
        packed=torch.cat(z,0);total=packed.sum(0);draw=sum(next(mats)@v for v in z)
        # Ready-only is per filled slot; good is per requested slot (empty=0).
        total[4:6]/=total[6].item();draw[:,4:6]/=draw[:,6:7].clone()
        total[:4]/=len(packed);draw[:,:4]/=len(packed)
        return total[:6],draw[:,:6]
    ta,sa=frac(A);tb,sb=frac(B)
    values=sa-sb
    return [(float(mean),*quantiles(x),x) for mean,x in zip(ta-tb,values.T)]

def ci(v):return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
def ratio(A,idx):
    M=torch.cat(A);return f'{int(M[:,idx].sum())}/{int(M[:,6].sum()) if idx in (4,5) else len(M)}'

# Conditional resampling exact distribution, no RNG or repeated selection. A theme with
# p of n true outcomes generates n Bernoulli events, mass propagated one at a time.
def exact(A,B,denom=None):
    na,nb=[sum(len(v) for v in M) for M in [A,B]]
    scale=math.lcm(na,nb) if denom is None else denom
    step1,step2=(scale//na,scale//nb) if denom is None else (1,1)
    dist=[1.]
    for seqs,step,flip in [(A,step1,False),(B,step2,True)]:
        for v in seqs:
            if not len(v): continue
            p=sum(v)/len(v);p=1-p if flip else p
            for _ in v:
                dist=[(1-p)*i+p*j for i,j in zip(dist+[0.]*step,[0.]*step+dist)]
    assert abs(sum(dist)-1)<1e-10
    def qtile(q):
        cum=0
        for i,y in enumerate(dist):
            cum+=y
            if cum>=q:return (i-nb*step2)/scale
        raise RuntimeError('bad probability mass')
    return (sum(sum(v) for v in A)*step1-sum(sum(v) for v in B)*step2)/scale,qtile(.025),qtile(.975)

def check_contrasts(m):
    intervals={};checks=[]
    for a,b in [('OFF6','ON6'),('OFF6','BOOK'),('OFF5','ON5'),('OFF11','ON11'),('HALF6','ON6'),('R2','R1'),('R3','R1'),('R3','R2'),('OFFpool','ONpool')]:
        AA,BB=m[a],m[b]; allresults=intervals[a,b]=bootstrap(AA,BB)
        for typ,idx in [('good',0),('ready',4)]:
            if (b=='BOOK' and typ=='good') or (typ=='ready' and not (b=='BOOK' or a.startswith('R'))): continue
            msg=f'{a}-{b} {typ}: '
            for who,i in [('old',idx),('new',idx+1)]:
                msg+=f'{who} {ratio(AA,i)} vs {ratio(BB,i)} {ci(allresults[i])}; '
            assert msg.rstrip() in OUT,msg
            print(msg.rstrip())
            if not a.startswith('R') and typ=='ready' and b!='BOOK':continue
            # D35 uses rank 251 at the low end. Verify agreement for prior printed contrasts explicitly.
            if typ=='good' or b=='BOOK':
                origv=allresults[idx]; oldci=ci([origv[0],float(origv[3].kthvalue(251).values),origv[2]])
                assert oldci in ORIG,(a,b,oldci)
                if oldci!=ci(origv):print('Original index convention changes this interval:',a,b,oldci)
                if (a,b) in [('OFF6','ON6'),('OFF6','BOOK'),('R3','R1'),('R3','R2'),('OFFpool','ONpool')]:
                    for i in [idx,idx+1]:
                        left,right=([[int(x) for x in v[:,i]] for v in group] for group in [AA,BB])
                        ref=exact(left,right)
                        threshold=-.15 if a=='OFF6' else 0.
                        val=allresults[i];assert abs(ref[0]-val[0])<1e-12
                        assert max(abs(x-y) for x,y in zip(ref,val))<.011
                        checks.append((a,b,'new' if i%2 else 'old',ref,val[1]>threshold,ref[1]>threshold))
        if (a,b) in [('R3','R2'),('R3','R1'),('R2','R1'),('OFF6','ON6')]:
            msg=f'both-readers {a} {ratio(AA,2)} {b} {ratio(BB,2)} {ci(allresults[2])}'
            assert msg in OUT;print(msg)
    print('10,000 within-stratum resamples; seed 0; ranks 250 and 9750. Verifier-only exact (infinite-draw) conditional intervals:')
    for a,b,k,ex,p,q in checks:
        print(a,b,k,ci(ex),'threshold decisions: simulated',p,'exact',q)
        if a!='OFFpool':assert p==q
    assert intervals['OFF6','BOOK'][4][1]<=-.15 and intervals['OFF6','BOOK'][5][1]>-.15
    return intervals

def diagnostics(rows,arms,m,ints):
    print('Quarter audit (exclude rechecks):')
    index={};gap=[]
    for k in range(4):
        block=rows[k*len(rows)//4:(k+1)*len(rows)//4]
        u,v=[sum(getattr(r,w)[0]==2 for r in block) for w in ['old','new']]
        msg=f'block {k+1} {len(block)} old/new ready {u} {v}';assert msg in OUT;print(msg)
        gap.append(u-v);index.update({r.rid:k for r in block})
    assert str(gap) in OUT;print('Opus minus Astra quarter gaps',gap)
    std={}
    for a in ['OFF6','ON6','R1','R2','R3']:
        pairs=[(t,r) for t,group in arms[a].items() for r in group if r]
        b=Counter(index[r.rid] for t,r in pairs)
        g=Counter(index[r.rid] for t,r in pairs if r.new[0]==2 and t in r.new[1])
        std[a]=sum(g[j]/b[j] for j in range(4))/4*len(pairs)/(20*len(arms[a]))
        weak=[LAB[t] for t,mat in zip(SETS[a],m[a]) if int(mat[:,1].sum())<10]
        msg=f'{a} order hits={[g[j] for j in range(4)]} filled={[b[j] for j in range(4)]}; equal-weight quarters x original fill fraction={std[a]:.4f}. Weak themes {len(weak)}/{len(arms[a])}: '+', '.join(weak)
        assert msg in OUT,msg;print(msg)
    for a,b in [('OFF6','ON6'),('R2','R1'),('R3','R1'),('R3','R2')]:
        msg=f'{a}-{b} order-standardized (not theme-standardized) {std[a]-std[b]:+.4f}; separate sensitivity, Astra ready x Opus tags (unadjusted): {ratio(m[a],3)} vs {ratio(m[b],3)} {ci(ints[a,b][3])}'
        assert msg in OUT,msg;print(msg)
    print('Weak = fewer than 10/20 good')
    for i,k in enumerate(['old','new']):
        d=[int(x[:,i].sum()-y[:,i].sum()) for x,y in zip(m['R3'],m['R2'])]
        msg=f'{k} delta counts {list(zip(LET,d))} positive {sum(z>0 for z in d)} zero {d.count(0)} negative {sum(z<0 for z in d)}'
        assert msg in OUT; print(msg)
        z=matrices((len(d),))[0]@torch.tensor(d,dtype=torch.float64)/220
        vals=(sum(d)/220,*quantiles(z));omit=[(sum(d)-x)/200 for x in d]
        msg=f'{k} theme CI {ci(vals)} leave-one-theme-out min={min(omit):+.3f} max={max(omit):+.3f}'
        assert msg in OUT; print(msg)
    ar={a:{(t,r.text) for t,grp in arms[a].items() for r in grp} for a in ['R2','R3']}
    common=ar['R2']&ar['R3']; texts=[{x for _,x in v} for v in ar.values()]
    msg=f'R3 / R2 shared exact text {len(set.intersection(*texts))} same theme & text {len(common)}'
    print(msg);assert msg in OUT
    print('Verifier-only sensitivity: cancel identical (target,text) slots; resample nonshared ones by arm/theme using original denominator. Not a new primary test.')
    for i,k in enumerate(['old','new']):
        rest=[]
        for a in ['R3','R2']:
            keep=[[as_tuple(t,r)[i] for r in group if (t,r.text) not in common] for t,group in arms[a].items()]
            assert sum(map(len,keep))==220-len(common)
            rest.append(keep)
        print(k,'R3-R2 exact with common slots cancelled',ci(exact(*rest,denom=220)))
    # Power diagnostic in units of these conditional draws, not population uncertainty.
    for a,b,i in [('OFF6','ON6',1),('OFF6','BOOK',5),('R3','R1',1),('R3','R2',1),('OFFpool','ONpool',1)]:
        val,_,_,sample=ints[a,b][i]
        se=float(sample.std(unbiased=False));print(f'Verifier-only {a}-{b} conditional SD {se:.4f} observed {val/se:+.2f} SD; illustrative fixed-SE normal 80% two-sided 5% detectable difference {(1.959964+.841621)*se:.4f}')

def check(rows,arms):
    print('\nARM AUDIT | grade 2 ready; good = ready & named fit over all slots, including empty failures. BOOK ready only.')
    m=audit_arms(arms);ints=check_contrasts(m);diagnostics(rows,arms,m,ints)
    return ints['OFF6','ON6'][1][1]>-.15, all(ints['R3',b][1][1]>0 for b in ['R1','R2'])
