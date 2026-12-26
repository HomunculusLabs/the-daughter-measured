"""Independent suffix, X2 matched support, selection, and stress-test calculations."""
import sys
sys.dont_write_bytecode=True
from recount import *
from collections import Counter
sys.stdout=open('pairs.log','w',buffering=1)
print('Pairs start stock',sha(weight),'threads',t.get_num_threads(),'nice',os.nice(0))
triples=fromgz(D/'twins.jsonl.gz');n=len(triples);assert n==8000
poems,x,free,raw,h,cases,at=data(); freq=t.bincount(x[free,1:].ravel(),minlength=V)
a,b,j=t.tensor([q[:3] for q in triples]).unbind(1);src=b-first; k=j-1
L=t.arange(n);assert t.equal(a,L+53900001) and len(set(b.tolist()))==n
# CDF inversion on every draw: entry before selected < grid mark <= selected cumulative value
cdf=h[:,:-1].contiguous().view(-1).cumsum(0); u=t.rand(1,generator=rng(),dtype=d); thresh=(L+u)*cdf[-1]/n
ix=src*(C-1)+k;assert (cdf[ix]>=thresh).all() and ((ix==0)|(cdf[ix-1]<thresh)).all()
counts=(m.W['bias'][0].exp()*57714/V).round().long()-1
rare=sorted([i for i in indices(wd).tolist() if v[i] not in ''.join(chars)],key=lambda i:counts[i].item())[:40]
forced=t.tensor(rare)[t.randint(40,(n,),generator=rng(seed+5))]
cache=readpt('twins.pt');names=['CAT','OWN','RARE'];Y=t.stack([encoded([row[3+i] for row in triples]) for i in range(3)])
for q in range(n):
    sn,source,jj,catarm,own,ra=triples[q];assert catarm[:jj-1]==ra[:jj-1]==own[:jj-1]==poems[source-first][1:jj]
    assert '貓' not in own[:jj] and catarm[jj-1]=='貓' and ra[jj-1]==v[forced[q]]
assert all(t.equal(cache['ARM'][label],arm) for label,arm in zip(names,Y))
print('prefix and selected positions, source seeds, CAT/RARE force and OWN noncat all validated',n,'unique source count',src.unique().numel(),'later OWN cats',int((Y[1]==cat).sum()))
restricted=wd[Y[1,L,k]]; narrow=m.encode('裏裡上下中間邊')
print('OWN-word-only',int(restricted.sum()),'of',n,'row 76',m.decode(indices(wh).tolist()))
for name in names:
    pred=cache['NEXT'][name].double();p=pred[:,wh].sum(1)
    print(name,f'all {p.mean():.1%} ({p.mean():.6%}), same restricted {p[restricted].mean():.1%} narrow {pred[:,narrow].sum(1).mean():.1%}')
print('frequency denominator 的',int(freq[lastchar]),'word alternatives',int(wd.sum()),'above filter',int((wd&(freq>=500*len(x)/300000)).sum()))
other=indices(wd&~lookup[:,:5].bool().any(1));dealt=sorted([int(freq[i]) for i in other if i!=lastchar],key=lambda h:abs(math.log(h/float(freq[lastchar]))))[:20]
print('的 range',min(dealt),max(dealt));del poems,x,raw,cdf,h
shadows=[refs(freq,g,i) for i,g in enumerate(members)]
# Use strings directly for character counts; the exchanged token is not in its own suffix.
columns=m.encode(''.join(chars));sections=[];off=0
for g in chars:sections.append(list(range(off,off+len(g))));off+=len(g)
flat=''.join(chars);locsnow=flat.index('雪');dim=len(flat)+1
ind=t.zeros(dim-1,5,dtype=d)
for i,cols in enumerate(sections):ind[cols,i]=1

def assay(window):
    H=[];out=[]
    for arm in range(3):
        rows=[]; allcounts=Counter()
        for q in triples:
            sample=q[arm+3][q[2]:q[2]+window];c=Counter(sample);allcounts.update(c)
            rows.append([c[z] for z in flat]+[len(sample)-sum(c[z] for z in marks+'＊貓')])
        out.append(rows);H.append(t.tensor([allcounts[z] for z in v],dtype=d))
    H=t.stack(H); R=t.tensor(out,dtype=d).transpose(0,1).contiguous()
    print('window',window,'word totals',R[:,:,-1].sum(0).tolist());cuts=distribution(H[0],H[1],shadows)
    handoff='full' if window==80 else '10';a0,c0=t.load(A/('pair-'+handoff+'.pt'),weights_only=True,map_location='cpu')
    print('audit matrix and cutoffs agree?',t.equal(a0,R[:,:2].transpose(0,1)),t.allclose(c0,cuts,atol=1e-10,rtol=0))
    # 1000 original draws reassembled from each source text
    tall=resample(R.reshape(n,-1)).reshape(-1,3,dim);rel=tall[:,:,:-1]/tall[:,:,[-1]];f=rel@ind;stat=f[:,0]/f[:,1]
    if window==80:compare('after full',stat,141)
    else:
        print('local aging',ci(stat[:,0]),'local winter',ci(stat[:,3]),'winter lower precise',float(stat[1:,3].sort().values[25]));assert ci(stat[:,3]) in brief[10]
    print('upper sort idx 974 vs 975',ci(stat[:,0],974),ci(stat[:,0]))
    print('snow',tall[0,:,locsnow].int().tolist(),'vs rare',ci(rel[:,0,locsnow]/rel[:,2,locsnow],974))
    return R,cuts

def stress(R,cuts,window,g):
    # Use a signed half-sum / half-difference, not the audit's subtract-and-add, for flips.
    mid=R[:,:2].sum((0,1))*.5;dx=(R[:,0]-R[:,1])*.5
    shuffled=[];boots=[]
    for z in range(40):
        sg=t.randint(2,(250,n),generator=g).to(d)*2-1;diff=sg@dx;shuffled.append(t.stack([mid+diff,mid-diff],1))
        if window==80:
            draw=t.randint(n,(250,n),generator=g);mult=t.bincount((draw+t.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n).double()
            boots.append((mult@R[:,:2].reshape(n,-1)).reshape(250,2,-1))
    if boots:
        U=t.cat(boots);r=rr(t.cat([U[:,:,:-1]@ind,U[:,:,[-1]]],2));crit=r.quantile(.9975,dim=0)
        print('bootstrap two-sided 10 tests: upper',*[f'{c:.3f}' for c in crit], 'max',classes[crit.argmax()]); assert crit.max()<1.5
    T=t.cat(shuffled);prop=T[:,:,:-1]/T[:,:,[-1]]
    for i in [0,3]:
        subset=prop[:,:,sections[i]];treated,otherRate=subset.sum(2).unbind(1)
        print('window',window,classes[i],'empirical critical',f'{cuts[i]:.4f}','flips',len(T))
        for mul in [1,1.5,2]:
            # screening only, no CI; test each deletion by direct summation over retained members
            adj=1-(mul-1)*treated/(1-treated)
            passmask=(mul*treated>=1.5*otherRate)&(mul*treated>cuts[i]*adj*otherRate)
            for z in range(subset.size(2)):
                rem=subset[:,:,t.arange(subset.size(2))!=z].sum(2)
                passmask&=(mul*rem[:,0]>=1.25*rem[:,1])
            print('multiplier',mul,'cleared',int(passmask.sum()),f'{passmask.double().mean():.2%}')

g=rng(531745)
for W in [80,10]:
    R,cuts=assay(W);stress(R,cuts,W,g);stamp('pair stress completed '+str(W))
for lam in [5.9,6.2]:
    def tail(mean,k):return math.fsum(math.exp(-mean)*mean**i/math.factorial(i) for i in range(k,100))
    k=next(i for i in range(1,100) if tail(lam,i)<=.025)
    print('Poisson',lam,'2.50% cutoff',k,f'null {tail(lam,k):.6%} detect {tail(1.5*lam,k):.2%}')
print('Pairs post',sha(weight));stamp('PAIR COMPLETE')
