"""Faster full-grid L1 replay. Attention at suffix queries only; share prefix K,V between all substitutions. Stock spot-check every grid."""
import sys
sys.dont_write_bytecode=True
from base import *
from daughter import rms_norm
sys.stdout=open('swaps.log','w',buffering=1)
print('L1 stock weights',digest(WEIGHT));ps,x,free,raw,h=sample(); n=len(x); fi=free.nonzero().flatten()
step=h.sum(0); freq=T.bincount(x[free,1:].flatten(),minlength=L)
# Key at i uses the first half of projected key at i-1, second half of projected key at i.
def query(X,H,name,head,at):
    # X = common prefix [P,128], H = branches [B,S,128], at = suffix length or 1
    P,S=len(X),H.shape[1]; T1=P+S; Q=(H[:,-at:]@W[name+'.q'].T)/(128**.5)
    k=W[name+'.k'].T; pre=X@k; rest=H@k
    kp=T.cat([T.nn.functional.pad(pre[:-1,:64],(0,0,1,0)),pre[:,64:]],-1)
    ks=T.cat([T.cat([pre[-1:,:64].expand(len(H),-1,-1),rest[:,:-1,:64]],1),rest[:,:,64:]],-1)
    s=T.cat([Q@kp.T,Q@ks.transpose(1,2)],-1)+W[f'position.{head}'][T1-at:T1,:T1]
    return s.masked_fill(T.ones(at,T1,dtype=T.bool).triu(T1-at+1),-T.inf)
def sweep(full,spot):
    A=full[:spot].clone();B=full[spot:].repeat(len(words),1);B[:,0]=words
    assert len(A)>=1
    xp=m.embed[A];ys=m.embed[B];S=B.shape[1]
    for level in range(2):
        common=rms_norm(xp); branch=rms_norm(ys); add=0;prefix_add=0
        for head in range(2):
            name=f'layers.{level}.heads.{head}'
            a=query(common,branch,name,head,S).softmax(-1)
            V1=common@W[name+'.v'].T; V2=branch@W[name+'.v'].T
            add=add+(a[:,:,:spot]@V1+a[:,:,spot:]@V2)@W[name+'.o'].T
            ap=m._scores(common[None],name,head)[0].softmax(-1); prefix_add=prefix_add+ap@V1@W[name+'.o'].T
        def finish(z):return z+(rms_norm(z)@W[f'layers.{level}.first'].T).relu()@W[f'layers.{level}.second'].T
        xp,ys=finish(xp+prefix_add),finish(ys+add)
    common=rms_norm(xp);branch=rms_norm(ys); q=query(common,branch,'pointer',2,1)[:,0]
    logits=branch[:,-1]@m.unembed.T+W['bias'][len(full)-1]
    scores=T.cat([logits,q],1).softmax(1); p=scores[:,:L].clone();p.scatter_add_(1,T.cat([A.expand(len(words),-1),B],1),scores[:,L:]);p[:,1]=0
    return (p.log()/.85).log_softmax(1)[:,cat]
near=neighbour(freq); g=rng(SEED+1); A=[]
while len(A)<400:
    end=T.multinomial(step,1,generator=g).item(); who=fi[T.randint(len(fi),(1,),generator=g)].item()
    if end<3 or not word[x[who,end]]:continue
    possible=[s for s in range(max(1,end-9),end) if word[x[who,s]]]
    if possible:A.append((who,end,possible[T.randint(len(possible),(1,),generator=g).item()]))
print('L1 first draw (row, length, earlier index in prompted text)',A[0], 'words',len(words),'distinct source poems',len(set(a for a,_,_ in A)))
print('L1 frequency range of 的 comparators:',int(freq[I['的']]),'versus',freq[near[I['的']]].tolist())
for tag in ['earlier','last']:
    y=T.zeros(len(A),L,dtype=dbl);gap=0
    for i,(who,end,earlier) in enumerate(A):
        spot=earlier if tag=='earlier' else end; path=x[who,:end+1]; y[i,words]=sweep(path,spot)
        subset=words[(i*31+T.arange(4)*97+7)%len(words)]
        args=path.repeat(len(subset),1);args[:,spot]=subset;ref=m.forward(args)[:,-1];ref[:,1]=-T.inf
        gap=max(gap,float((y[i,subset]-(ref/.85).log_softmax(-1)[:,cat]).abs().max()))
        assert gap<1e-9,gap
        if (i+1)%100==0:stamp(f'L1 {tag} {i+1}')
    print('stock spot comparisons',4*len(A),'max abs log p difference',gap)
    ids=groups[0]; w=freq[ids].double()/freq[ids].sum(); nbr=T.tensor([near[c] for c in ids]); score=(y[:,ids]-y[:,nbr].mean(-1))@w
    boot=score[T.randint(len(A),(1000,len(A)),generator=rng())].mean(1).exp().sort().values
    pct=(y.mean(0)[shadows(ids,near,100)]@w < y.mean(0)[ids]@w).double().mean()
    print(f'L1 {tag} aging {score.mean().exp():.2f} [{boot[25]:.2f}, {boot[975]:.2f}] larger than {pct:.1%}')
    fac={a:float((y[:,a].mean()-y[:,near[a]].mean()).exp()) for a in near}
    for label,keep in [('reported',lambda a:freq[a]>=500*n/300000),('all positive',lambda a:freq[a]>0)]:
        rank=sorted((a for a in fac if keep(a)),key=lambda a:-fac[a]);print(tag,label,len(rank),'; '.join(f'{V[a]} {fac[a]:.2f}' for a in rank[:8]+rank[-2:]))
    print('aging',', '.join(f'{V[c]} {fac[c]:.2f}' for c in ids))
print('SWAPS COMPLETE',digest(WEIGHT));assert stocksha==digest(WEIGHT)
