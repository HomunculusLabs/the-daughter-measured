"""Independent geometry, H2 decisions, marginal-deletion baselines, CI and permutation audit."""
import sys, copy, math
sys.dont_write_bytecode=True
from auditlib import *
sys.stdout=open('statistics.txt','w',buffering=1)
m=begin()
import torch as t
W=m.W; D=W['descriptors']; V=len(m.vocab)
py,keys=read_labels(m); ext,icu=read_labels(m,True)
han=t.where(keys[3]>=0)[0]
labels=keys[-1]

def sheet():
    count=0
    for row in D[:96]:
        z,y=row[row<.3],row[row>.3]
        assert z.numel()+y.numel()==V and y.min()-z.max()>=.30
        count+=1
    comp(f'tags rows 0-95 clean={count} marks={int((D[:96]>.3).sum()):,} tagged={int((D[:96]>.3).any(0).sum())}')
    words=m.decode(t.where(D[48]>.3)[0]); names='聲梨枝衣歌答返月暖盈點影紙樂等聽玉'
    comp(f'row 48 n={len(words)} {words}, overlap with D15 main names {len(set(words)&set(names))}/{len(names)}')
    tied={}
    for k,a in W.items():
        s=a.flatten().sort().values; e=s[1:]==s[:-1]; repeated=t.zeros_like(s,dtype=t.bool); repeated[:-1]|=e; repeated[1:]|=e
        if int(repeated.sum())*2>=len(s): tied[k]=len(s)
    print('high-repeat tensors by adjacent equal values',tied)
    assert set(tied)=={'descriptors','bias','position.0','position.1','position.2'}
    total=sum(a.numel() for a in W.values()); fixed=sum(tied.values())
    comp(f'tie fingerprint n_tensors={len(W)} n_values={total:,} >=0.50={fixed:,} rest={total-fixed:,}')
    diff=t.where(icu[-1]!=labels)[0]
    comp(f'ICU classified {len(ext)} rhyme classes {int(icu[-1].max())+1}')
    comp('ICU class disagreements '+str(len(diff))+' '+' '.join(c+':'+py[c]+'/'+ext[c] for c in m.decode(diff)))

def cosine(a):
    gram=a.T@a; n=gram.diag().sqrt(); return gram/(n[:,None]*n[None,:])
# AUC directly count wins and half-ties against negatives; separate midranks for permutation.
def aucs(desc,sim,code,perm=False):
    print('geometry',desc)
    i,j=t.combinations(han,r=2).T
    ok=code[0][i]!=code[0][j]
    i,j=i[ok],j[ok]
    score=sim[i,j]
    for key,value in zip(['rhyme','initial','tone'],[code[-1],code[1],code[2]]):
        pos=value[i]==value[j]
        yes=score[pos]; no=score[~pos].sort().values
        wins=t.searchsorted(no,yes); high=t.searchsorted(no,yes,right=True)
        a=float((wins+high).sum())/(2*len(yes)*len(no))
        comp(f'AUC same {key}: {a:.3f} ({len(yes)} pairs) full={a:.8f}')
        if key=='rhyme': headline=a
    if perm:
        _,index,cnt=t.unique(score,return_inverse=True,return_counts=True)
        mid=(cnt.cumsum(0)-(cnt-1)/2)[index]
        g=rng(151201); vals=[]
        for n in range(1000):
            y=labels.clone(); y[han]=labels[han[t.randperm(len(han),generator=g)]]
            mask=y[i]==y[j]; k=int(mask.sum()); vals.append((float(mid[mask].sum())-k*(k+1)/2)/(k*(len(mask)-k)))
        comp(f'H1 label shuffles: n={len(vals)} seed=151201 mean={sum(vals)/len(vals):.6f} max={max(vals):.6f}')
        assert headline>max(.80,max(vals))
    return headline

def loss_check(poems):
    seq=t.tensor([m.encode(p) for p in poems[:40]])
    def loss(vec_in,vec_out):
        variant=copy.copy(m); variant.embed=vec_in; variant.unembed=vec_out
        out=variant.forward(seq[:,:-1]); y=seq[:,1:]
        return float(t.nn.functional.nll_loss(out.transpose(1,2),y))
    base=loss(m.embed,m.unembed)
    cut=[m.embed,m.unembed]
    for i,side in enumerate(['input','output']): cut[i]=cut[i]-D[96:].T@W[side+'.meaning'][:,96:].T
    wo_sound=loss(*cut)-base
    wo_desc=loss(W['input.word'].T,W['output.word'].T)-base
    wo_word=loss(m.embed-W['input.word'].T,m.unembed-W['output.word'].T)-base
    comp(f'raw nats per char seeds 1..40, {seq[:,1:].numel()} targets: stock={base:.3f} drop sound={wo_sound:+.3f} drop all descriptors={wo_desc:+.3f} drop both word matrices={wo_word:+.3f}')

def identity(raw):
    aa=Counter(a for _,a,b in raw); bb=Counter(b for _,a,b in raw); n=len(raw)
    same=sum(a==b for _,a,b in raw); exp=sum(aa[c]*bb[c] for c in aa)/(n*n)
    comp(f'identical {same}/{n} = {same/n:.4%} vs {exp:.4%} raw chance; {same/n:.1%} vs {exp:.1%}')

def redeal(data,seed,desc):
    g=rng(seed); _,a,b=data.T.contiguous(); n=len(a)
    # Jointly read numerator sums and number of nonself edges per deal.
    sim=S.clone().fill_diagonal_(0.)
    agree=(labels[:,None]==labels[None,:]).double().fill_diagonal_(0.)
    lookup=t.stack([sim,agree,1-t.eye(V)],dim=-1).reshape(-1,3)
    def tally(y):
        return lookup.index_select(0,(a*V+y)).sum(0)
    obs=tally(b); T=float(obs[0]/n); nh=int(obs[1]); assert int(obs[2])==n
    sample=t.stack([tally(b.index_select(0,t.randperm(n,generator=g))) for _ in range(2000)])
    tbar,rbar=(sample[:,:2]/sample[:,2:]).T
    c=float(tbar.quantile(.95)); test=T>c
    print(desc,'H2',test)
    comp(f'n={n} hits={nh} deals=2000 seed={seed} same_class={nh/n:.4f} vs {rbar.mean():.4f} ({nh/n:.1%} vs {rbar.mean():.1%}); T={T:.4f} vs {tbar.mean():.4f} 95th={c:.4f}')
    return test

def remove_particles(data):
    drop=t.tensor(m.encode('了呢啊呀嗎吧啦嘛也兮的著過麼'))
    return data[~t.isin(data[:,1:],drop).any(1)]

def bootstrap(data,name,lab):
    # Resample blocks. Compute expectation by grouping marginals by rhyme
    # and subtracting identity mass. For T use dot product of weighted sums.
    which,left,right=data.T; block=which//40
    def hist(z,w): return t.bincount(block*w+z,minlength=240*w).reshape(240,w).double()
    matches=t.bincount(block[lab[left]==lab[right]],minlength=240).double()
    scores=t.bincount(block,weights=S[left,right],minlength=240)
    draw=t.randint(240,(2000,240),generator=rng(151204))
    indexes=t.cat([t.arange(240)[None,:],draw]); w=t.stack([t.bincount(ix,minlength=240) for ix in indexes]).double()
    l=w@hist(left,V); r=w@hist(right,V)
    ll=w@hist(lab[left],18); rr=w@hist(lab[right],18)
    n=l.sum(1); same=(l*r).sum(1); denom=n*n-same
    rate=(w@matches)/n; chance=((ll*rr).sum(1)-same)/denom
    normalized=D[96:]/D[96:].norm(dim=0)
    t0=(((l@normalized.T)*(r@normalized.T)).sum(1)-same)/denom
    delta=(w@scores)/n-t0; ratio=rate/chance
    comp(f'{name}: observed hits={int(matches.sum())}/{int(n[0])} expected={n[0]*chance[0]:.3f}')
    for k,a in [('rate',rate),('chance',chance),('rhyme minus chance (pp)',100*(rate-chance)),('T minus chance',delta),('tilt',ratio)]:
        lo,hi=t.quantile(a[1:],t.tensor([.025,.975]))
        comp(f'{name} {k} = {a[0]:.6f} [{lo:.6f}, {hi:.6f}]')
    return float(ratio[0]),float(hi)

def labels_null(data,threshold):
    # Keep a matrix of observed edge multiplicity and of eligible marginal cross products.
    _,a,b=data.T; n=len(a)
    counts=t.bincount(V*a+b,minlength=V*V).reshape(V,V).double()
    expect=t.outer(counts.sum(1),counts.sum(0)).fill_diagonal_(0)
    total=float(expect.sum()); g=rng(151205); scores=[]
    for _ in range(2000):
        lab=labels.clone(); lab[han]=labels[han[t.randperm(len(han),generator=g)]]
        mask=(lab[:,None]==lab[None,:])
        obs=float(counts.masked_select(mask).sum()); denom=float(expect.masked_select(mask).sum())
        scores.append(obs/n*total/denom)
    scores=t.tensor(scores); hit=int((scores>=threshold).sum())
    comp(f'word pairs fixed: shuffled-label tilt n=2000 seed=151205 median={scores.median():.6f} central 95% [{scores.quantile(.025):.6f}, {scores.quantile(.975):.6f}] at least observed={hit}/2000 add-one upper p={(hit+1)/2001:.6f}')

sheet(); S=cosine(D[96:]); aucs('D15',S,keys,True)
assert aucs('ICU',S,icu)>=.95
for desc,mat in [('input',W['input.word']),('output',W['output.word']),('tags',D[:96])]: aucs(desc,cosine(mat),keys)
for which,seed in [('corpus.txt',20261324),('corpus-fresh.txt',20261374),('new',151203)]:
    poems=read_corpus(which); ends,raw,keep,pages=lines(m,poems); identity(raw)
    data=t.tensor(keep); decision=redeal(data,seed,which)
    if which=='corpus.txt': loss_check(poems); assert not decision
    elif which=='corpus-fresh.txt': assert decision and not redeal(remove_particles(data),20261379,'anchor ex particles')
    else:
        tilt,upper=bootstrap(data,'D15 pooled',labels); assert upper<1.5 and decision
        bootstrap(remove_particles(data),'D15 ex particles',labels); bootstrap(data,'ICU pooled',icu[-1])
        labels_null(data,tilt)
        votes=[redeal(data[data[:,0]//400==k],151300+k if k else 151202,'group '+str(k+1)) for k in range(24)]
        comp(f'fresh 400-poem H2 passes {sum(votes)}/{len(votes)}; first={votes[0]}')
print('statistics receipt mismatches',mismatches)
gate('post')
