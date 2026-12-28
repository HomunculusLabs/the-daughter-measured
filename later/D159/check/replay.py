"""D159-v. Independent replay of archived sampling experiment; no original analysis imports.
Run via the assigned dpy from the verifier directory. Output uses output.txt and replay.pt here.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, time, os, warnings, json, math
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch as t
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR
src=Path('../20261227-burn-D159')
old=Path('../20261225-burn-D52-repl.cut1')
raw=(src/'output.txt').read_text()
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pre='42a755c7f732043f173d6cfc42789c5eaf5456b31a07edc192193aec55f18852'
clock=time.monotonic()

def log(*args):
    line=' '.join(map(str,args))
    print(line,flush=True)
    with open('output.txt','a') as h: print(line,file=h)

def guards(label):
    for f,h in [(Path('PREREG.md'),'1a1646a4af4d9b8781233f778b4dec1f763973836c7618b2fdc11b2597bbacf1'),(src/'PREREG.md',pre),(Path(WDIR)/'model.safetensors','7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')]:
        x=sha(f); log(label,f,x); assert x==h and (f==Path('PREREG.md') or h in raw)

def setup():
    guards('D159-v begin')
    m=load(threads=1)
    log('cpu',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),t.__version__,'T 0.85, 80 draws; k=200 or untruncated; mask ＊ before truncation')
    assert t.get_num_threads()==1 and m.embed.dtype==t.double and m.id['＊']==1 and m.id['~']==0
    return m

def policy(z,k):
    # Compare against the first excluded value after removing ＊. Order statistic
    # via unsorted top-k+1 followed by min. Count equals at the cutoff against us.
    z=z.clone(); z[...,1]=-t.inf
    if k:
        limit=z.topk(k+1,sorted=False).values.amin(-1,keepdim=True)
        z.masked_fill_(z<=limit,-t.inf)
    return (z/.85).softmax(-1)

def ge_rank(lp,tok):
    return (lp>=lp[...,tok,None]).sum(-1) - (lp[...,1]>=lp[...,tok]).long()

def all_de(m,ids):
    # Counterfactual last-token substitution, all positions in parallel. At j, the
    # query reads 的; before j, K,V come from the unmodified main stream. Diagonal
    # uses the query token, with first half-key still arriving from j-1. At j=0
    # the counterfactual (no initial prompt) will be discarded. No KV cache.
    N,L=ids.shape; d=m.c['width']; de=m.id['的']; W=m.W
    diag=t.arange(L); fut=t.ones((L,L),dtype=t.bool).triu(1)
    def norm(x): return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
    def proj(x,key): return t.nn.functional.linear(x,W[key])
    def scores(x,y,label,h):
        k=proj(x,label+'.k'); r=proj(y,label+'.k')
        k[:,1:,:d//2]=k[:,:-1,:d//2].clone(); k[:,0,:d//2]=0
        r[:,:,:d//2]=k[:,:,:d//2]
        q=proj(x,label+'.q'); u=proj(y,label+'.q')
        a=t.bmm(q,k.mT); b=t.bmm(u,k.mT)
        b[:,diag,diag]=(u*r).sum(-1)
        pos=W['position.'+str(h)][:L,:L]
        def end(z): return (z/math.sqrt(d)+pos).masked_fill_(fut,-t.inf)
        return end(a),end(b)
    v=m.embed[ids]; alt=m.embed[de].view(1,1,-1).expand_as(v)
    for l in range(m.c['layers']):
        base=f'layers.{l}.'; x,y=norm(v),norm(alt)
        for h in range(m.c['heads']):
            name=base+f'heads.{h}'
            a,b=scores(x,y,name,h); a=a.softmax(-1); b=b.softmax(-1)
            vx,vy=proj(x,name+'.v'),proj(y,name+'.v')
            v=v+proj(t.bmm(a,vx),name+'.o')
            alt=alt+proj(t.bmm(b,vx)+b.diagonal(dim1=1,dim2=2).unsqueeze(-1)*(vy-vx),name+'.o')
        def mlp(z): return z+proj(proj(norm(z),base+'first').relu(),base+'second')
        v=mlp(v); alt=mlp(alt)
    x,y=norm(v),norm(alt)
    _,b=scores(x,y,'pointer',2)
    # Common softmax denominator cancels for ranks and temperature scaling. Use
    # it anyway for validation against the stock log probability, including ＊.
    vocab=proj_readout=y@m.unembed.T+W['bias'][:L]
    p=t.cat([vocab,b],dim=-1).softmax(-1)
    r=p[:,:,:len(m.vocab)].contiguous(); copy=p[:,:,len(m.vocab):]
    dst=ids.unsqueeze(1).expand(-1,L,-1).clone(); dst[:,diag,diag]=de
    r.scatter_add_(2,dst,copy)
    return r[:,1:].log()

def test_branch(m):
    # Independent direct-prefix panel. Also verify a forced boundary tie in policy.
    g=t.Generator().manual_seed(159000)
    ids=t.randint(2,len(m.vocab),(4,80),generator=g);ids[:,0]=0; ids[1,1:]=m.id['的']
    x=all_de(m,ids); error=0.
    for i in range(1,80):
        h=ids[:,:i+1].clone(); h[:,-1]=m.id['的']
        ref=m.forward(h)[:,-1]
        error=max(error,float((x[:,i-1]-ref).abs().max()))
    assert error<1e-10
    z=-t.arange(384,dtype=t.double); z[201]=z[200]
    assert (policy(z,200)>0).sum()==199
    log('independent parallel 的 check positions',len(ids)*79,'max abs log diff',error,'boundary tie k=200 keeps 199 PASS')

def exact_early(m):
    cat=m.id['貓']; de=m.id['的']; x=t.tensor([[0]]); w=t.ones(1,dtype=t.double); fixed=0.
    for j in range(3):
        lp=t.cat([m.forward(u)[:,-1] for u in x.split(512)])
        p=policy(lp,200); assert ((p>0).sum(1)==200).all()
        v=w*p[:,cat]; fixed+=float(v.sum()); log('early draw',j+1,'prefix count',len(x),'first hit mass',float(v.sum()),'positive',int(v.count_nonzero()))
        if j<2:
            p[:,cat]=0
            val,ind=p.topk(200); w=(val*w[:,None]).flatten()
            x=t.cat([x.repeat_interleave(200,dim=0),ind.flatten()[:,None]],dim=1)
            assert abs(float(w.sum())+fixed-1)<1e-12
    # Evaluate the 4th-token hazard only if 的 is actually supported on draw 3.
    keep=p[:,de]>0; x=x[keep]; w=w[keep]*p[keep,de]; x=t.nn.functional.pad(x,(0,1),value=de)
    q=t.cat([policy(m.forward(u)[:,-1],200)[:,cat] for u in x.split(512)])
    via=w*q; fixed+=float(via.sum()); log('draw 4 legal 的 routes',int(via.count_nonzero()),'mass',f'{via.sum():.12g}','fixed',f'{fixed:.3g}')
    assert int(via.count_nonzero())==10 and math.isclose(fixed,json.loads((src/'search.json').read_text())['exact'],rel_tol=1e-12)
    return fixed

sizes=[1536,1536,1536,1536,3072,6144,3072,16384]
def replay(m,num,n):
    name=src/f'arm{num}.pt'; assert sha(name) in raw
    a=t.load(name,weights_only=True,map_location='cpu'); tok='月月月月幸幸貓貓'[num-1]
    hit=m.id[tok]; de=m.id['的']; k=0 if num%2 else 200; cond=num not in [3,4]
    assert (a['pre'],a['arm'],a['n'],a['token'],a['k'],a['cond'])==(pre,num,n,tok,k,cond)
    ids=a['ids'].long(); assert ids.shape==(n,81) and (ids[:,0]==0).all() and (ids!=1).all()
    if cond: assert (ids!=hit).all()
    g=t.Generator().manual_seed(1592800+num)
    # Generate all uniforms up front. Checking the next ID falls into exactly its
    # re-normalized CDF bin everywhere + induction from ~ verifies each draw.
    uni=t.rand((n,80),dtype=t.double,generator=g)
    q=t.empty((n,80),dtype=t.double); maxerr=0.; brancherr=0.
    if num==8:
        pd=t.empty_like(q[:,1:]); qd=t.empty_like(pd)
    for start in range(0,n,32):
        s=slice(start,start+32); x=ids[s,:-1]; obs=ids[s,1:]
        lp=m.forward(x); r=ge_rank(lp,hit)
        assert t.equal(r,a['rank'][s]),('rank',num,start)
        prob=policy(lp,k); q[s]=prob[...,hit]
        if num==8:
            pd[s]=prob[:,:-1,de]
            b=all_de(m,x); br=ge_rank(b,hit)
            assert t.equal(br,a['brank'][s]),('branch rank',start)
            ix=br<=k; h=t.zeros_like(br,dtype=t.double)
            if ix.any(): h[ix]=policy(b[ix],k)[:,hit]
            qd[s]=h
            select=x[:,1:]==de
            if select.any(): brancherr=max(brancherr,float((b[select]-lp[:,1:][select]).abs().max()))
        if cond: prob[...,hit]=0.
        prob/=prob.sum(-1,keepdim=True)
        end=prob.cumsum(-1).gather(-1,obs.unsqueeze(-1)).squeeze(-1)
        begin=end-prob.gather(-1,obs.unsqueeze(-1)).squeeze(-1)
        assert ((uni[s]>=begin)&(uni[s]<end)).all(),('draw',num,start)
        if (start+32)%4096==0: log('progress arm',num,start+32,'elapsed',round(time.monotonic()-clock,2))
    maxerr=float((q-a['q']).abs().max()); assert maxerr<1e-10 and t.equal(q>0,a['q']>0)
    if cond:
        total=-t.expm1(t.log1p(-q).sum(-1))
    else:
        total=(ids[:,1:]==hit).any(1).double()
    dev=float((total-a['total']).abs().max()); assert dev<1e-10
    log('arm',num,'seed',g.initial_seed(),tok,k or 'full','N',n,'conditioned',cond,'CDF and ranks match',uni.numel(),'max q diff',maxerr,'total diff',dev,'mean',f'{total.mean():.12g}','elapsed',round(time.monotonic()-clock,2))
    out={'q':q,'total':total}
    if num==8:
        assert t.equal(pd>0,a['pd']>0) and t.equal(qd>0,a['qd']>0)
        deerr=max(float((a['pd']-pd).abs().max()),float((a['qd']-qd).abs().max()))
        log('branch ranks checked',pd.numel(),'legal positives',int((pd*qd).count_nonzero()),'pd/qd max diff',deerr,'overlapping 的 count',int((ids[:,1:-1]==de).sum()),'overlap max log error',brancherr)
        assert max(deerr,brancherr)<1e-10
        out.update(pd=pd,qd=qd)
    return out

@t.inference_mode()
def main():
    Path('output.txt').write_text('D159-v independent recomputation 2026-12-27\n')
    m=setup(); test_branch(m); early=exact_early(m)
    results={i:replay(m,i,n) for i,n in enumerate(sizes,1)}
    results['early']=early
    t.save(results,'replay.pt')
    log('complete arms',len(sizes),'histories',sum(sizes),'draw checks',80*sum(sizes),'elapsed',round(time.monotonic()-clock,2),'replay.pt sha256',sha('replay.pt'))
    guards('D159-v replay end')

if __name__=='__main__': main()
