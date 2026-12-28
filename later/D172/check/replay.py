"""Independent flattened verification of D172 cells. Stock forward on ordinary strings, no tree.
For nonterminal positions remove copy contributions by subtracting cache. For alternative
last tokens, evaluate only the new query with separate current/previous score terms.
Use dpy replay.py from this folder, with the originals untouched.
"""
import sys
sys.dont_write_bytecode=True
from core import *

def norm(p):
    p[...,1]=0
    return p/p.sum(-1,keepdim=True)

def plain(m,ids,trace=None):
    c={};fn=m._scores
    def tap(x,name,num):
        trace[name]=x[:,:-1]
        return fn(x,name,num)
    if trace is not None:m._scores=tap
    try:p=m.forward(ids,c)[:,-4:].exp()
    finally:
        if trace is not None: del m._scores
    pcopy=t.zeros_like(p);pcopy.scatter_add_(2,ids.unsqueeze(1).expand(-1,4,-1),c['copy'][:,-4:])
    return t.stack([norm(p.clone()),norm(p-pcopy),norm(p.pow(1/.85))])

def flat_addendum(m,xs,z):
    # Reproduce D172's published *specific* spot-check, including its rounding.
    n=0;mx=0.
    for u,xi in enumerate([0,191,192,383]):
        for si,mi in it.product(range(2),range(16)):
            vi=(mi+u*2+si)%9; a=xs[xi]+S[si]+M[mi]+V[vi]+'的'
            dist=plain(m,t.tensor([m.encode(a+ch) for ch in leaves]))
            for j,p in enumerate(dist):
                q=p[0,2]; items=[('Pverb',p[0,0,m.id[V[vi]]]),('entry',p[0,1,m.id['的']])]
                bins=[q[m.encode(chs)].sum() for chs in (H,P,T,L)]; items.extend(zip(['qH','qP','qT','qL','qO'],bins+[1-sum(bins)]))
                for a1,w in enumerate(words):items.append(('q'+w,q[m.id[w[0]]]*p[a1,3,m.id[w[1]]]))
                items.append(('qparticleH',sum(q[m.id[f]]*p[k,3,m.encode(H)].sum() for k,f in enumerate(parts,len(words)))))
                for label,val in items:
                    n+=1;mx=max(mx,abs(float(val-z[j,xi,si,mi,vi,labels.index(label)])))
    print('Replicated flat pairs',n,'max abs (unrounded)',mx,'as reported',format(mx,'.4g'))
    origline('PASS direct flat-path',str(n),format(mx,'.4g'),show=True)
    assert n==5760 and mx<1e-9

def suffixes(m,cache,ids):
    # B independent prefixes of length l; evaluate each next token as the last query.
    w=m.W; b,l=ids.shape; leaf=t.tensor(m.encode(leaves)); d=m.c['width']; h=d//2
    def layernorm(x):return x*t.rsqrt((x*x).sum(-1,keepdim=True)/d+1e-6)
    def score(a,prefix,name,i):
        q=a@w[name+'.q'].T
        prior=prefix@w[name+'.k'].T
        prev=q[:,:,:h]@prior[:,:,:h].transpose(-1,-2)
        now=q[:,:,h:]@prior[:,:,h:].transpose(-1,-2)
        selfk=a@w[name+'.k'][h:].T
        now=t.cat((now,(q[:,:,h:]*selfk).sum(-1,keepdim=True)),-1)
        now[:,:,1:]+=prev
        return now/(d**0.5)+w['position.'+str(i)][l,:l+1]
    state=m.embed[leaf].unsqueeze(0).expand(b,-1,-1)
    for layer in range(m.c['layers']):
        a=layernorm(state);block='layers.'+str(layer);residual=state
        for i in range(m.c['heads']):
            name=block+'.heads.'+str(i);prefix=cache[name]
            att=score(a,prefix,name,i).softmax(-1)
            ctx=att[:,:,:l]@prefix+att[:,:,l:]*a
            residual=residual+(ctx@w[name+'.v'].T)@w[name+'.o'].T
        relu=(layernorm(residual)@w[block+'.first'].T).clamp_min(0)
        state=residual+relu@w[block+'.second'].T
    a=layernorm(state); logits=a@m.unembed.T+w['bias'][l]; vocab=logits.exp(); ptr=score(a,cache['pointer'],'pointer',2).exp()
    mass=vocab.scatter_add(-1,ids[:,None].expand(-1,len(leaves),-1),ptr[:,:,:l]);mass.scatter_add_(-1,leaf[None,:,None].expand(b,-1,-1),ptr[:,:,l:])
    return t.stack((norm(mass.clone()),norm(vocab),norm(mass.pow(1/.85))))

def check(m,z,xs):
    vb=m.encode(V);de=m.id['的'];leafids=m.encode(leaves)
    assert m.id['＊']==1 and '鳥' not in m.vocab and len(set(leaves))==len(leaves)
    O=''.join(x for x in m.vocab if x not in H+P+T+L+'＊')
    assert all('\u3400'<=x<='\u9fff' for x in T+L+O) and len(H+P+T+L+O)==383
    sets=[H,P,T,L,O,'。',H+P,pron,T+'月天',L[2:],L+'月天','名聲','時']
    mask=t.tensor([[float(c in subset) for subset in sets] for c in m.vocab],dtype=dt)
    maxerr=t.zeros((3,len(labels)),dtype=dt);leaferr=t.zeros(3,dtype=dt);n=0
    # Pairs for TV: group-wise energy distance calculated anew on each subject and X.
    comps=t.zeros((3,2,9,384),dtype=dt)
    pairlist=[]
    for ref in (C,B):
        i=[M.index(a)-1 for a in N]; k=[M.index(a)-1 for a in ref]
        pairs=[list(it.product(i,k)),list(it.combinations(i,2)),list(it.combinations(k,2))]
        pairlist.append([(list(a),list(b)) for a,b in (zip(*group) for group in pairs)])
    for x,a in enumerate(xs):
        for s,subj in enumerate(S):
            for indices in [range(1,16),range(1)]:
                strings=[m.encode(a+subj+M[k]+verb+'的'+leaves[(x+s)%len(leaves)]) for k in indices for verb in V]
                ids=t.tensor(strings);cache={}; dist=plain(m,ids,cache); other=suffixes(m,cache,ids[:,:-1]);
                d=(other[:,:,(x+s)%len(leaves)]-dist[:,:,3]).abs().amax((1,2));leaferr=t.maximum(leaferr,d)
                cm=t.arange(len(strings));v=dist[:,cm,0,ids[:,-3]];pre=dist[:,:,1];q=dist[:,:,2];e=pre[:,:,de]
                compounds=q[:,:,leafids[:7]]*other[:,:,t.arange(7),m.encode(''.join(w[-1] for w in words))]
                delayed=(q[:,:,leafids[7:]]*(other[:,:,7:]@mask[:,0])).sum(-1)
                val=t.cat((v.unsqueeze(-1),e.unsqueeze(-1),pre@mask[:,:5],q@mask,compounds,
                           t.stack([compounds[:,:,:2].sum(-1),compounds[:,:,2:6].sum(-1),delayed,delayed+q@mask[:,0]],-1)),-1)
                ref=z[:,x,s,indices.start:indices.stop].reshape_as(val)
                err=(val-ref).abs().amax(1);maxerr=t.maximum(maxerr,err); n+=len(strings)
                assert t.isfinite(err).all() and err.max()<1e-9 and leaferr.max()<1e-9,(x,s,err.amax(0),leaferr)
                if indices.start:
                    p=pre.reshape(3,15,9,384)
                    for r,arr in enumerate(pairlist):
                        # .5 is per token TV; then subtract equal-weight within means.
                        diffs=[(p[:,i]-p[:,j]).abs().mean(1) for i,j in arr]
                        comps[:,r]+=(2*diffs[0]-diffs[1]-diffs[2])/4
        if (x+1)%64==0 or x==0:print('Through X',x+1,'strings',n,'max abs',maxerr.max().item(),'alt leaf vs flat',leaferr.max().item(),time.strftime('%H:%M:%S'))
    print('Replayed unbranched stock XSmV的 plus rotating leaf',n,'strings, every readout; max abs by metric',*zip(labels,maxerr.max(0).values.tolist()))
    assert n==384*2*16*9
    print('Independent suffix-vs-flat distribution worst |difference| per mode',*zip(modes,leaferr.tolist()))
    comps/=len(xs)*len(S)
    for mo,mode in enumerate(modes):
        for r,group in enumerate('CB'):
            for v,verb in enumerate(V):
                contribution=comps[mo,r,v]; value=contribution[de];rank=int((contribution>=value).sum());top=contribution.argsort(descending=True)[:5]
                txt=f'TV {mode} {group} {verb} total={contribution.sum():+.6f} 的 rank {rank} term={value:+.6f} largest '+' '.join(f'{vis(m.vocab[j])}:{contribution[j]:+.6f}' for j in top)
                assert txt in rows,txt
                if verb=='想': print('recalculated',txt)
    print('TV terms, ranks, totals and top five match across',comps.shape[:-1].numel(),'conditions')

if __name__=='__main__':
    start('replay.py'); m=load(threads=1);assert m.embed.device.type=='cpu' and m.embed.dtype==dt
    with t.inference_mode():
        xs=[row['X'] for row in jsonl(orig/'panel.jsonl')]; z=cells(); flat_addendum(m,xs,z); check(m,z,xs)
    finish()
