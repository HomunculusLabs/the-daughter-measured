"""D128. Run in this directory with the campaign's dpy analyze.py.

No generated text used to choose the contrasts. Stock model, in-memory local edits.
The only cached inputs are archived poems; positions t are zero based.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, gzip, math, json, time, itertools
from pathlib import Path
try:
    import numpy as np
except ModuleNotFoundError as e:
    if e.name != 'numpy':
        raise
    # Same already-unpacked read-only local NumPy wheel as D87. No install.
    sys.path.append('~/.cache/uv/archive-v0/7TJG-v8aCu3xJpYh')
    try:
        import numpy as np
    finally:
        sys.path.pop()

HERE = Path(__file__).resolve().parent
assert Path.cwd()==HERE
RUNS = HERE.parent
sys.path.insert(0, str(RUNS.parent))
from tools.common import load, WDIR, poem
from daughter import rms_norm as norm
import torch
import torch.nn.functional as F
sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
start = time.monotonic()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
weight = Path(WDIR)/'model.safetensors'
reg = HERE/'PREREG.md'
archive = RUNS/'20261225-xmas-D68/stock-poems.jsonl.gz'
W_SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
P_SHA = 'da619a0fbc852fb72709aa9c9d92e53a7f8931d9f39206d4ba5545e630b5702b'
D_SHA = 'd59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4'
FIRST, NPOEMS, NS, SAMPLES, NBOOT = 68000001, 40000, 2048, 1282026, 2000
MARKS, CUES = '~的。一', '冬歲'
CUTS = ['intact','V','K','E','Eeq','Vh0','Vh1','Vmean','Vswap','KV']
READS = ['raw','mute','write','writeMute']
TOL=1.e-9
print('D128 | 2026-12-27 | Daughter EIM-1 | internal penultimate × cue | prior D80-v')
print('gate start weights',sha(weight),'registration',sha(reg),'code',sha(__file__))
assert sha(weight)==W_SHA and sha(reg)==P_SHA and sha(archive)==D_SHA
print('gate D68 stock',sha(archive),'numpy',np.__version__,'torch',torch.__version__)
m=load(threads=1)
W=m.W
ix=m.id
assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
assert len(m.vocab)==384 and ix['＊']==1 and m.c['width']==128 and m.c['layers']==m.c['heads']==2
M=torch.tensor([ix[c] for c in MARKS]); C=torch.tensor([ix[c] for c in CUES]); moon=ix['月']
scale=math.sqrt(128)
print('CPU threads=1 float64 | sites per broad stratum',NS,'selection rng',SAMPLES)
print('planning MDE pp at SD=20, design=1.25, 80%% power nominal normal 95%%: %.4f'%((1.96+0.84)*20*math.sqrt(1.25/NS)))
print('Readouts: raw unmasked T=1; mute = vocabulary renormalized; write,writeMute mask id 1 then T=0.85. Next token 月.')
print('Boot: 95%% percentiles, paired resample of poems with all selected sites, draws=%d; pp=percentage points'%NBOOT)


def get_pages():
    # Decode all archived arms for the exact full-text exclusion. Do not score them.
    exclude=set()
    for old,expect in [('20261224-wave4-D30',3),('20261224-wave4-D37',6)]:
        files=sorted((RUNS/old).glob('corpus-*.txt.gz'))
        assert len(files)==expect
        for p in files:
            with gzip.open(p,'rt',encoding='utf8') as f:
                oldtexts=[l.rstrip('\n').replace('⏎','\n') for l in f]
            assert all(len(z)==81 and z[0]=='~' for z in oldtexts)
            exclude.update(oldtexts)
            print('exclude',old,p.name,len(oldtexts),sha(p))
    ids=np.empty((NPOEMS,81),dtype=np.int64); keep=np.ones(NPOEMS,dtype=bool)
    with gzip.open(archive,'rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            row=json.loads(line); z=row['text']
            assert row['seed']==FIRST+i and row['label']=='stock (original weights)'
            assert len(z)==81 and z[0]=='~' and '＊' not in z
            ids[i]=[ix[c] for c in z]; keep[i]=z not in exclude
            if i in (0,NPOEMS//2,NPOEMS-1):
                assert poem(m,FIRST+i)==z, ('regeneration',i)
    assert i+1==NPOEMS
    print(f'gate poems={NPOEMS} seeds {FIRST}..{FIRST+NPOEMS-1} stock bare ~ + 80 at 0.85; regenerate first/middle/last 3/3; excluded exact overlaps D30/D37={sum(~keep)}')
    assert FIRST>30024000 and FIRST>3704000
    # Mask indexed by (poem,t). Cue position t; don't look at who followed it.
    prev=np.roll(ids,1,axis=1)
    valid=np.zeros_like(ids,dtype=bool); valid[:,2:80]=keep[:,None]
    broad=np.zeros_like(valid)
    rng=np.random.default_rng(SAMPLES)
    for p in MARKS[:2]:
        indices=np.flatnonzero(valid & (prev==ix[p]))
        chosen=rng.choice(indices,size=NS,replace=False)
        broad.flat[chosen]=True
        print('sample origin',p,'eligible',len(indices),'selected',len(chosen))
    natural=valid & np.isin(prev,M.numpy()) & np.isin(ids,C.numpy())
    narrow=natural & np.isin(prev,M[:2].numpy())
    union=broad | narrow
    assert broad.sum()==2*NS and not np.any(union & ~valid)
    for name,mask in [('broad',broad),('natural_all',natural),('natural_core',narrow),('overlap',broad&narrow),('cross_union',union)]:
        print('PANEL',name,'sites',mask.sum(),'poems',mask.any(1).sum())
    return torch.from_numpy(ids),broad,natural,narrow,union


def mlp(x,l):
    return x + (norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T


def scores_hist_last(pre,z,n,i):
    """pre: normalized states through t-1, z: R states at t. Return scores only for t.
    The last key is [k[t-1,:64], k[t,64:]]. Keep its shifted dot for K.
    """
    t=pre.size(1)
    q=z @ W[n+'.q'].T
    k=pre @ W[n+'.k'].T
    shifted=torch.cat((F.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),dim=-1)
    kcur=z @ W[n+'.k'].T[... ,64:]
    prior=(q[:,:,:64]*k[:, -1:, :64]).sum(-1,keepdim=True)/scale
    current=(q[:,:,64:]*kcur).sum(-1,keepdim=True)/scale
    s=torch.cat(((q @ shifted.transpose(1,2))/scale,prior+current),dim=2)+W[f'position.{i}'][t,:t+1]
    return s,prior


def ov(h,n):
    return (h @ W[n+'.v'].T) @ W[n+'.o'].T


def apply(a,v,u):
    return a[:,:,:-1] @ v + a[:,:,-1:] * u


def writer(p):
    lp=p.log(); lp[...,1]=-torch.inf
    return (lp/.85).softmax(-1)


def readouts(on,off):
    out=torch.stack((on,off,writer(on),writer(off)),dim=-2)
    assert torch.isfinite(out).all() and out.min()>=0 and (out.sum(-1)-1).abs().max()<1e-10
    return out


def factual(ids):
    """Straight stock forward incl. pointer, recover vocabulary mass from the cache."""
    cache={}; on=m.forward(ids,cache)[:,-1,:].exp()
    copied=torch.zeros_like(on).scatter_add_(1,ids,cache['copy'][:,-1])
    vocab=on-copied
    assert vocab.min()>-1e-14
    vocab=vocab.clamp_min(0)
    return readouts(on,vocab/vocab.sum(-1,keepdim=True))


def batch(stems,full=False):
    """[B,t-1] -> [B,4,2,cut,readout] in probability units, plus match diagnostics.
    Earlier states shared only when all preceding input is identical. Never pad future tokens.
    """
    B=stems.size(0); t=stems.size(1)+1; b=4*B
    history=torch.cat((stems.repeat_interleave(4,0),M.repeat(B)[:,None]),dim=1)
    x=m.embed[history]; z=m.embed[C].expand(b,2,-1)
    h=norm(x); hz=norm(z)
    rows=[]; additions=0; matchcost=0
    for i in range(2):
        n=f'layers.0.heads.{i}'
        v,u=ov(h,n),ov(hz,n)
        additions=additions + m._scores(h,n,i).softmax(-1) @ v
        s,part=scores_hist_last(h,hz,n,i)
        a=s.softmax(-1)
        sk=s.clone(); sk[:,:,-1:]-=part; ak=sk.softmax(-1)
        # Per-head, per-cell vector norm mismatch. Only central four cells enter.
        mass=a[:,:,:-1]*v.norm(dim=-1).unsqueeze(1)
        err=(mass[:,:,:-1]-mass[:,:,-1:]).square().reshape(B,4,2,t-1)
        matchcost=matchcost + err[:,:2].sum((1,2))
        rows.append((a,ak,v,u))
    j=matchcost.argmin(1); assert (j>=0).all() and (j<=t-2).all()
    jj=j.repeat_interleave(4); r=torch.arange(b)
    prev=[]; earlier=[]; base=z; key=z; mid=0; swap=0; prevk=0
    for a,ak,v,u in rows:
        base=base+apply(a,v,u); key=key+apply(ak,v,u)
        prev.append(a[:,:,-2:-1]*v[:,-1:])
        prevk=prevk+ak[:,:,-2:-1]*v[:,-1:]
        earlier.append(a[r,:,jj].unsqueeze(-1)*v[r,jj].unsqueeze(1))
        values=v[:,-1].reshape(B,4,-1)
        meanv=values[:,:2].mean(1,keepdim=True).expand(B,4,-1).reshape(b,1,-1)
        other=values[:,[1,0,2,3]].reshape(b,1,-1)
        mid=mid+a[:,:,-2:-1]*meanv; swap=swap+a[:,:,-2:-1]*other
    pv=sum(prev); ev=sum(earlier); pn=pv.norm(dim=-1); en=ev.norm(dim=-1)
    scaled=ev*torch.where(en>0,pn/en,torch.ones_like(en)).unsqueeze(-1)
    eqerr=(scaled.norm(dim=-1)-pn).masked_fill(en==0,0).abs().max()
    assert eqerr<1e-10
    cuts=[base,base-pv,key,base-ev,base-scaled,base-prev[0],base-prev[1],base-pv+mid,base-pv+swap,key-prevk]
    assert len(cuts)==len(CUTS)
    # Control versions 。,一 are unchanged by the ~ <-> 的 swap.
    assert (cuts[8]-base).reshape(B,4,2,-1)[:,2:].abs().max()<1e-12
    x=mlp(x+additions,0)
    z=mlp(torch.stack(cuts,dim=2).reshape(b,2*len(cuts),128),0)
    h=norm(x); hz=norm(z); additions=0; az=0
    for i in range(2):
        n=f'layers.1.heads.{i}'
        v,u=ov(h,n),ov(hz,n)
        additions=additions+m._scores(h,n,i).softmax(-1) @ v
        a=scores_hist_last(h,hz,n,i)[0].softmax(-1)
        az=az+apply(a,v,u)
    h=norm(mlp(x+additions,1)); hz=norm(mlp(z+az,1))
    ptr=scores_hist_last(h,hz,'pointer',2)[0]
    logits=hz @ m.unembed.T+W['bias'][t]
    both=torch.cat((logits,ptr),dim=-1).softmax(-1)
    ids=torch.cat((history[:,None,:].expand(-1,z.size(1),-1),C.repeat_interleave(len(cuts))[None,:,None].expand(b,-1,1)),dim=-1)
    on=both[:,:,:384].clone().scatter_add_(2,ids,both[:,:,384:])
    out=readouts(on,logits.softmax(-1)).reshape(B,4,2,len(cuts),4,384)
    assert (out[:,2:,:,0]-out[:,2:,:,8]).abs().max()<1e-10
    dose=torch.stack([pn,en,rows[0][0][:,:,-2],rows[1][0][:,:,-2]],dim=-1).reshape(B,4,2,4)
    return (out if full else out[...,moon].clone()),j,dose


def literal(ids,j,cut):
    """Second implementation for gates: full sequence, change the value rows
    for the last query before attention @ value; use raw unshifted key in K.
    Each row of ids has one of the four penultimates and one of the two cues.
    """
    x=m.embed[ids]; B,T=ids.shape; r=torch.arange(B)
    for l in range(2):
        h=norm(x); add=0; pieces=[]
        for i in range(2):
            n=f'layers.{l}.heads.{i}'
            s=m._scores(h,n,i)
            if not l and cut in ('K','KV'):
                q=h[:,-1] @ W[n+'.q'].T
                k=h[:,-1] @ W[n+'.k'].T
                s[:,-1,-1]=(q[:,64:]*k[:,64:]).sum(1)/scale+W[f'position.{i}'][T-1,T-1]
            a=s.softmax(-1); v=h @ W[n+'.v'].T; o=W[n+'.o'].T
            add=add+(a @ v) @ o
            if not l:
                pieces.append((a,v,o))
        if not l:
            if cut=='Eeq':
                d=[]
                for k in (T-2,j):
                    w=sum(a[r,-1,k,None]*(v[r,k] @ o) for a,v,o in pieces)
                    d.append(w.norm(dim=-1))
                ratio=torch.where(d[1]>0,d[0]/d[1],torch.ones_like(d[0]))
            read=0
            for i,(a,v,o) in enumerate(pieces):
                v=v.clone()
                if cut in ('V','KV',f'Vh{i}'):
                    v[:,-2]=0
                if cut=='E':
                    v[r,j]=0
                if cut=='Eeq':
                    v[r,j]=v[r,j]*(1-ratio[:,None])
                if cut=='Vmean':
                    v[:,-2]=(norm(m.embed[M[:2]]) @ W[f'layers.0.heads.{i}.v'].T).mean(0)
                if cut=='Vswap':
                    p=ids[:,-2]; q=torch.where(p==M[0],M[1],torch.where(p==M[1],M[0],p))
                    v[:,-2]=norm(m.embed[q]) @ W[f'layers.0.heads.{i}.v'].T
                read=read+((a[:,-1:] @ v) @ o).squeeze(1)
            add[:,-1]=read
        x=mlp(x+add,l)
    x=norm(x); logits=x @ m.unembed.T+W['bias'][:T]
    p=torch.cat([logits,m._scores(x,'pointer',2)],-1).softmax(-1)[:,-1]
    on=p[:,:384]+torch.zeros_like(p[:,:384]).scatter_add_(1,ids,p[:,384:])
    return readouts(on,logits[:,-1].softmax(-1))


def check_reader(pages):
    mx={cut:0. for cut in CUTS+['stock']}; n=0
    for t in [2,5,17,41,79]:
        stems=pages[[t,t+21],:t-1]
        pred,j,dose=batch(stems,True)
        ids=torch.cat((stems.repeat_interleave(8,0),torch.cartesian_prod(M,C).repeat(len(stems),1)),dim=1)
        # Directly recalculate all candidate removal costs using full stock attention.
        cache={}; m.forward(ids,cache); cost=0
        for i in range(2):
            name=f'layers.0.heads.{i}'; v=ov(norm(m.embed[ids]),name)
            norms=(cache[name][:,-1,:,None]*v).norm(dim=-1).reshape(len(stems),8,t+1)
            cost=cost+(norms[:,:4,:-2]-norms[:,:4,-2:-1]).square().sum(1)
        assert torch.equal(j,cost.argmin(1))
        for ci,cut in enumerate(CUTS+['stock']):
            ref=factual(ids) if cut=='stock' else literal(ids,j.repeat_interleave(8),cut)
            err=(pred[:,:,:,ci%len(CUTS)].reshape_as(ref)-ref).abs().max().item()
            mx[cut]=max(mx[cut],err); assert err<TOL,(t,cut,err)
        n+=len(ids)
    print('gate literal vs optimized raw+mute+both sampler readouts, all vocabulary, endings',n,'t=2,5,17,41,79; independently matched indices PASS')
    for k,v in mx.items(): print('gate',k,'max_abs=%.3g'%v)


def groups(keys,max_batch):
    for t in np.unique(keys[:,1]):
        loc=np.flatnonzero(keys[:,1]==t)
        for a in range(0,len(loc),max_batch):
            sub=loc[a:a+max_batch]
            yield t,sub,keys[sub,0]


def measure(pages,broad,natural,narrow,union):
    keys=np.argwhere(union); p,t=keys.T; pg=pages.numpy()
    b=broad[p,t]; sel=narrow[p,t]
    u=pg[p,t-1]; c=pg[p,t]
    J=np.full(len(p),-1); D=np.full((len(p),4,2,4),np.nan)
    P=np.full((len(p),4,2,len(CUTS),4),np.nan)
    for ti,k,pi in groups(keys,72):
        out,j,dose=batch(pages[pi,:ti-1]); J[k]=j.numpy(); D[k]=dose.numpy(); P[k]=out.numpy()
    assert ((J>=0)&(J<=t-2)).all() and np.isfinite(P).all() and np.isfinite(D).all()
    print('gate all matches earlier, no-op Vswap controls and Eeq norms PASS; cross elapsed %.2f s'%(time.monotonic()-start))
    nkeys=np.argwhere(natural); npid,nt=nkeys.T
    fact=np.full((len(nkeys),4),np.nan)
    for ti,k,pi in groups(nkeys,64):
        fact[k]=factual(pages[pi,:ti+1])[:,:,moon].numpy()
    assert np.isfinite(fact).all()
    nu=pg[npid,nt-1]; nc=pg[npid,nt]; ny=pg[npid,nt+1]==moon
    iscore=np.isin(nu,M[:2].numpy())
    assert np.array_equal(keys[sel],nkeys[iscore])
    factual_pred=P[np.flatnonzero(sel),(u[sel]==M[1].item()).astype(int),(c[sel]==C[1].item()).astype(int),0,:]
    err=np.max(np.abs(factual_pred-fact[iscore]))
    print('gate factual core all stock vs factorial n=%d all readouts max_abs=%.3g'%(sel.sum(),err))
    assert err<TOL
    # All facts and intervention cells retained, not model states or weights.
    np.savez_compressed('sites.npz',seed=p+FIRST,t=t,original_prev=u,original_cue=c,broad=b,selected=sel,
        j=J,marks=np.array(list(MARKS)),cues=np.array(list(CUES)),cuts=np.array(CUTS),reads=np.array(READS),
        probabilities=P,diagnostics=D,diagnostic_labels=np.array(['normV','normE','a0prev','a1prev']),
        natural_seed=npid+FIRST,natural_t=nt,natural_prev=nu,natural_cue=nc,natural_probs=fact,natural_next_moon=ny)
    print('sites.npz sha256',sha('sites.npz'),'dimensions probabilities: site × penult × cue × cut × readout',P.shape)
    print('cuts',CUTS,'readouts',READS)
    print('\nNATURAL PAIRS ONLY (no input interventions). Probability columns %, conditional on the observed pair. Actual follows in archived writing.')
    for a,z in itertools.product(MARKS,CUES):
        mask=(nu==ix[a])&(nc==ix[z]); n=mask.sum(); npoem=len(np.unique(npid[mask])); y=ny[mask].sum()
        if n:
            on,off,won,woff=100*fact[mask].mean(0)
            print(f'FACT {a}{z} n={n} poems={npoem} raw={on:.3f} mute={off:.3f} write={won:.3f} writeMute={woff:.3f} actual={y}/{n} ({100*y/n:.3f}%)'+(' LOW N' if npoem<30 else ''))
        else: print('FACT',a+z,'n=0')
    return p,t,u,c,b,sel,J,D,P


def boots(values,poems,seed):
    """Preserve site weighting (ratio of totals), pairs and all within-poem repeats."""
    shape=values.shape[1:]; flat=values.reshape(len(poems),-1)
    un,inv,cnt=np.unique(poems,return_inverse=True,return_counts=True); g=len(un)
    per=np.zeros((g,flat.shape[1]),dtype=float)
    np.add.at(per,inv,flat)
    rng=np.random.default_rng(seed); out=[]
    for i in range(0,NBOOT,100):
        size=min(NBOOT-i,100)
        idx=rng.integers(0,g,size=(size,g))+np.arange(size)[:,None]*g
        freq=np.bincount(idx.ravel(),minlength=size*g).reshape(size,g).astype(float)
        out.append((freq @ per)/(freq @ cnt)[:,None])
    return np.concatenate(out).reshape((NBOOT,)+shape)


def bounds(arr):
    return np.percentile(arr,[2.5,97.5],axis=0)


def fmt(val,bs,d=3):
    lo,hi=bounds(bs)
    return f'{val:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]'


def report(label,mask,nseed,dat,detail):
    p,t,u,c,b,sel,J,dose,Y=dat
    q=Y[mask]*100; n=len(q); poems=p[mask]; g=len(np.unique(poems))
    print(f'\nCROSS {label}: sites={n} poems={g} unique-seed resample rng={nseed}'+(' DESCRIPTIVE ONLY <30 poems' if g<30 else ''))
    if n==0: return [False,False],False
    # shape: site, mark, cut, readout. D and I use pp, per-site indicator in percent.
    d=q[:,:,0]-q[:,:,1]
    flip=100.*((d[:,0]>0)&(d[:,1]<0))
    metrics=np.concatenate((d,flip[:,None]),axis=1)
    D=metrics.mean(0); B=boots(metrics,poems,nseed)
    I=D[0]-D[1]; ib=B[:,0]-B[:,1]
    ctrl=D[2]-D[3]; cb=B[:,2]-B[:,3]
    levels=q.mean(0)
    assert np.max(np.abs(D[:4]-(levels[:,0]-levels[:,1])))<1e-9
    assert np.max(np.abs(I-(q[:,0,0]-q[:,1,0]-q[:,0,1]+q[:,1,1]).mean(0)))<1e-9
    signs=[]; paths=[]
    if detail==2:
        dg=dose[mask,:2]
        def sums(v): return v.mean((0,1,2))
        vn,en,ah0,ah1=sums(dg)
        print(f'DOSE cells ~的 Vnorm={vn:.5f} Enorm={en:.5f} meanRatio={en/vn:.5f} Ezero={(dg[...,1]==0).sum()} meanLag={(t[mask]-J[mask]).mean():.3f} a0prev={ah0:.5f} a1prev={ah1:.5f}')
    for r,mode in enumerate(READS):
        ck=(g>=30 and bounds(B[:,0,0,r])[0]>0 and bounds(B[:,1,0,r])[1]<0)
        if r<2: signs.append(bool(ck))
        l=levels[:,:,0,r]
        print('LEVEL',mode,' '.join(f'{a}冬={l[h,0]:.3f} {a}歲={l[h,1]:.3f}' for h,a in enumerate(MARKS)))
        print('PAIR',mode,' '.join('D'+a+'='+fmt(D[h,0,r],B[:,h,0,r]) for h,a in enumerate(MARKS)),
              'I='+fmt(I[0,r],ib[:,0,r]),'ctrl='+fmt(ctrl[0,r],cb[:,0,r]),'bothSigns%='+fmt(D[4,0,r],B[:,4,0,r]),'pass='+str(bool(ck)))
        if detail==2:
            print('SE',mode,'D~ %.3f D的 %.3f I %.3f'%(B[:,0,0,r].std(ddof=1),B[:,1,0,r].std(ddof=1),ib[:,0,r].std(ddof=1)))
        if detail==0: continue
        hasbase=bool(g>=30 and bounds(ib[:,0,r])[0]>0)
        gate=[hasbase]
        for k,cut in enumerate(CUTS[1:],start=1):
            rel=I[k,r]/I[0,r]; rb=ib[:,k,r]/ib[:,0,r]
            low,hi=bounds(rb)
            test=None
            if cut in ('V','K','E'):
                test=bool(low>=-.20 and hi<=.20) if cut=='V' else bool(low>.50)
                gate.append(test)
            if detail==2 or (r<2 and cut in ('V','K','E','Eeq')):
                print(f'CUT {mode} {cut} D~={D[0,k,r]:+.3f} D的={D[1,k,r]:+.3f} D。={D[2,k,r]:+.3f} D一={D[3,k,r]:+.3f}',
                      'I='+fmt(I[k,r],ib[:,k,r]),'residual='+fmt(rel,rb,4),
                      'loss='+fmt(I[0,r]-I[k,r],ib[:,0,r]-ib[:,k,r]),
                      'bothSigns%%=%.3f'%D[4,k,r],('test='+str(test) if test is not None and detail==2 and r<2 else 'diagnostic'))
        if r<2: paths.append(all(gate))
        if detail==2 and r<2:
            print('PATH',label,mode,'I>0; V inside +/-0.20; K,E lower>0.50:',gate,'P=',all(gate))
    return signs,all(paths)


def main():
    pages,broad,natural,narrow,union=get_pages()
    check_reader(pages)
    dat=measure(pages,broad,natural,narrow,union)
    p,t,u,c,b,sel,J,D,P=dat
    print('\nINTERVENTIONS. LEVEL=%, PAIR/CUT=pp (winter minus 歲), I=D~ minus D的, ctrl=D。 minus D一, bothSigns%=within-stem reversal. CIs paired by poem. Residual = ratio of mean I to intact; loss = intact minus cut in pp.')
    print('Vh0,Vh1 = one head; Vmean=shared value; Vswap=exchange ~ and 的 values only; KV=remove preceding self-key half, then subtract t-1 write under new routing; Eeq=dose stress.')
    rb=[]; pb=[]; sn=[]
    for h,a in enumerate(MARKS[:2]):
        signs,path=report('broad-prev-'+a,b&(u==ix[a]),20261227+h,dat,2)
        rb.append(signs); pb.append(path)
    for h,z in enumerate(CUES):
        signs,_=report('selected-cue-'+z,sel&(c==ix[z]),20261237+h,dat,1)
        sn.append(signs)
    for h,a in enumerate(MARKS[:2]):
        report('selected-prev-'+a,sel&(u==ix[a]),20261247+h,dat,1)
        for k,z in enumerate(CUES):
            report('selected-pair-'+a+z,sel&(u==ix[a])&(c==ix[z]),20261257+2*h+k,dat,0)
    print('\nGATE identities PASS. Counts include overlaps once per panel. Registered tests use raw and mute only.')
    tests={'R':all(v[0] for v in rb),'M':all(v[1] for v in rb),'N':all(map(all,sn)),'P':all(pb)}
    total=sum(tests.values()); verdict='SUPPORTED' if total==4 else ('PARTIALLY SUPPORTED' if total else 'REFUTED')
    last=poem(m,20261227)
    Path('poem.txt').write_text(last+'\n',encoding='utf8')
    print('stock poem seed 20261227 sha256',sha('poem.txt'))
    print('gate end weights',sha(weight),'registration',sha(reg))
    assert sha(weight)==W_SHA and sha(reg)==P_SHA and sha(archive)==D_SHA
    print('GATES PASS | D128',tests,f'{total}/4',verdict,'elapsed %.2f s'%(time.monotonic()-start))

if __name__=='__main__':
    main()
