"""D96. Run with the campaign dpy, from this folder. No weights are saved.
All indices are zero-based EXCEPT singular ranks, which start at 1 (largest).
"""
import sys
sys.dont_write_bytecode = True
import contextlib
import csv
import hashlib
import math
import os
from pathlib import Path
import time
import traceback

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd().resolve()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
START = time.monotonic()
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FROZEN = {'bias','descriptors','position.0','position.1','position.2'}
LAYERS = [f'layers.{i}' for i in range(2)]
HEADS = [f'{l}.heads.{i}' for l in LAYERS for i in range(2)]
TRAIN = ([s+'.'+t for s in ('input','output') for t in ('word','meaning')]
         + [n+'.'+t for n in HEADS for t in 'qkvo']
         + [l+'.'+t for l in LAYERS for t in ('first','second')] + ['pointer.q','pointer.k'])
R = 1999
NPOEM = 96
TEMP = 0.85
SEED = 960000
CHUNK = 12
SIG = 0.05
RUN = '20261225-burn-D96'

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def progress(x):
    print(f'{time.monotonic()-START:.1f}s {x}',file=sys.__stdout__,flush=True)

def gen(i):
    return torch.Generator(device='cpu').manual_seed(SEED+i)

def Q(a, probs=(.025,.5,.975)):
    return torch.quantile(a, torch.tensor(probs,dtype=a.dtype), dim=0)

def fvec(xs,fmt='.7g'):
    return ','.join(format(float(x),fmt) for x in xs)

def hitp(x,ref,upper=True):
    return (1+int(((ref>=x) if upper else (ref<=x)).sum()))/(1+len(ref))

def pr(s):
    e=s.square()
    return e.sum(-1).square()/e.square().sum(-1)

def grampr(x):
    return x.square().sum().square() / (x@x.T).square().sum()

def centered(x):
    y = x-x.mean(1,keepdim=True)
    return y-y.mean(0,keepdim=True)

def cv(x):
    return x.std(dim=-1,correction=0)/x.mean(-1)

def dispersion(row,col):
    return torch.maximum(cv(row)*math.sqrt(col.shape[-1]),cv(col)*math.sqrt(row.shape[-1]))

def signs(shape,g):
    return torch.empty(shape).bernoulli_(.5,generator=g).mul_(2).sub_(1)

def perms(n,b,g):
    return torch.stack([torch.randperm(n,generator=g) for _ in range(b)])

def chunks(N,bs=32):
    for i in range(0,N,bs):
        yield min(bs,N-i)

def random_matrices(x,kind,g):
    # x has unit Frobenius norm. Return singular values and CVs of unit-F references.
    m,n=x.shape
    sv=[]; length=[]
    for b in chunks(R):
        if kind=='G':
            z=torch.randn((b,m,n),generator=g)
            z /= z.norm(dim=(1,2),keepdim=True)
        elif kind=='P':
            z = x.reshape(-1)[perms(m*n,b,g)].view(b,m,n)
        else:
            assert kind=='S'
            z = x * signs((b,m,n),g)
        r=z.norm(dim=2); c=z.norm(dim=1)
        if kind=='S':
            assert float((r-x.norm(dim=1)).abs().max())<1e-12
            assert float((c-x.norm(dim=0)).abs().max())<1e-12
        length.append(torch.stack([cv(r),cv(c),dispersion(r,c)],-1))
        ev=torch.linalg.eigvalsh(z@z.mT)
        assert float((ev.sum(1)-1).abs().max())<1e-10 and ev.min()>-1e-12
        sv.append(ev.clamp_min_(0).sqrt_().flip(1))
    return torch.cat(sv),torch.cat(length)

def null_rows(x,i,gauss):
    y=x/x.norm(); shape=tuple(x.shape)
    if shape not in gauss:
        gauss[shape]=random_matrices(y,'G',gen(1000+shape[1]))
    return {'G':gauss[shape], 'P':random_matrices(y,'P',gen(2000+i)),
            'S':random_matrices(y,'S',gen(3000+i))}

def registered_spectral(x,s,refs):
    rp=pr(refs['S'][0]); t=refs['P'][1][:,2]
    d=dispersion(x.norm(dim=1),x.norm(dim=0))
    p1=hitp(pr(s),rp,False); p2=hitp(d,t)
    r1=float(pr(s)/rp.median()); r2=float(d/t.median())
    return r1,p1,(r1<=.80 and p1<=SIG/26),r2,p2,(r2>=1.30 and p2<=SIG/26)

def transfer(A,B,g):
    # A @ Pi @ B. Trace(G_A Pi G_B Pi^T) avoids repeated matrix products.
    h=A.shape[1]; assert h==B.shape[0]
    real=A@B; x=real.square().sum(); G=A.T@A; H=B@B.T
    vals=[]
    for b in chunks(R):
        I=perms(h,b,g); S=signs((b,h),g)
        v=(G*H[I[:,:,None],I[:,None,:]]*S[:,:,None]*S[:,None,:]).sum((1,2))
        if not vals:
            check=(A@(B[I[0]]*S[0,:,None])).square().sum()
            assert torch.allclose(v[0],check,rtol=1e-10,atol=1e-12)
        vals.append(v)
    z=torch.cat(vals)
    ratio=float(x/z.median()); p=hitp(x,z)
    return dict(real=float(x),ref=Q(z),ratio=ratio,p=p,passes=(ratio>=1.25 and p<=SIG/14),
                pr=float(grampr(real)),sv1=float(torch.linalg.svdvals(real)[0]),
                theory=float(A.square().sum()*B.square().sum()/h))

def controls():
    print('\nSYNTHETIC sanity controls (fixed examples, not a population power estimate)')
    g=gen(5000); iid=torch.randn(128,128,generator=g)
    spike=iid+signs((128,1),g)@signs((1,128),g)*.65
    hetero=iid.clone(); hetero[:,:12]*=4
    gauss={}
    for i,(k,x) in enumerate([('iid',iid),('spike',spike),('inflated',hetero)]):
        s=torch.linalg.svdvals(x)
        r1,p1,h1,r2,p2,h2=registered_spectral(x,s,null_rows(x,100+i,gauss))
        print(f'control {k} H1={int(h1)} PRratio={r1:.5f} pS={p1:.6f} H2={int(h2)} CVratio={r2:.5f} pP={p2:.6f}')
    A=iid.clone(); A[:,:16]*=6
    for name,B in [('uncoupled',torch.randn(128,128,generator=g)),('aligned',A.T)]:
        d=transfer(A,B,g)
        print(f"control {name} H4={int(d['passes'])} gain={d['ratio']:.6f} p={d['p']:.6f}")

def spectral_scan(m,svd,local):
    gauss={}; stats={}
    print('\nMATRIX INVENTORY. Raw stored weights; norm extrema and IDs zero-based. SV rank 1 is largest.')
    print('Null order G=fixed-F Gaussian, P=entry permutation, S=independent signs. Intervals q025,median,q975. Edge = q95 of maximum null singular value; n>edge descriptive.')
    with open('spectra.tsv','w') as f,open('norms.tsv','w') as nf:
        sp=csv.writer(f,delimiter='\t',lineterminator='\n'); ns=csv.writer(nf,delimiter='\t',lineterminator='\n')
        ns.writerow(['matrix','axis','index0','label','L2','fraction_sq'])
        sp.writerow(['matrix','rank1','sigma','weight_share','local_share','U_peak_i0','V_peak_i0']+
                    [f'{kind}_{q}' for kind in 'GPS' for q in ('q025','median','q975')])
        for i,k in enumerate(TRAIN):
            x=m.W[k]; U,s,Vh=svd[k]; a,b=x.shape; F=float(x.norm()); rms=F/math.sqrt(x.numel())
            rows=x.norm(dim=1); cols=x.norm(dim=0); d=dispersion(rows,cols)
            e=s.square()/F**2; cdf=e.cumsum(0); alpha=local[k]
            def kmin(t): return int((cdf<t).sum())+1
            rank12=int((s>s[0]*1e-12).sum()); rank6=int((s>s[0]*1e-6).sum())
            lo=rms*(math.sqrt(b)-math.sqrt(a)); hi=rms*(math.sqrt(a)+math.sqrt(b))
            print(f'\nM {k} shape={a}x{b} F={F:.7g} RMS={rms:.7g} s1={s[0]:.7g} smin={s[-1]:.7g} rank12={rank12} rank6={rank6} null_left={a-rank12} null_right={b-rank12} cond={s[0]/s[-1]:.6g}')
            print(f'  PR={pr(s):.5f} PR_double_center={grampr(centered(x)):.5f} stable={1/e[0]:.5f} k90={kmin(.90)} k99={kmin(.99)} top1_pct={100*e[0]:.5f} tail32_pct={100*e[-32:].sum():.5f} MP=[{lo:.6g},{hi:.6g}] aboveMP={int((s>hi).sum())} belowMP={int((s<lo).sum())}')
            for lab,L in [('row',rows),('col',cols)]:
                print(f'  {lab} min={L.min():.7g}@{int(L.argmin())} median={Q(L)[1]:.7g} max={L.max():.7g}@{int(L.argmax())} CV={cv(L):.6f}')
                for j,w in enumerate(L.tolist()):
                    ch={'\n':'⏎',' ':'␣'}.get(m.vocab[j],m.vocab[j]) if len(L)==384 else ''
                    ns.writerow([k,lab,j,ch,f'{w:.12g}',f'{(w/F)**2:.12g}'])
                if len(L)==384:
                    print('  low5=',repr(m.decode(L.argsort()[:5].tolist())),'high5=',repr(m.decode(L.argsort(descending=True)[:5].tolist())))
            refs=null_rows(x,i,gauss); bands=[]; beyond={}
            for name,(svs,lens) in refs.items():
                ps=pr(svs); tops=svs[:,0]*F; ed=float(Q(tops,(.95,))[0]); beyond[name]=int((s>ed).sum())
                print(f'  {name} PR=[{fvec(Q(ps))}] pLow={hitp(pr(s),ps,False):.6f} s1=[{fvec(Q(tops))}] pHigh={hitp(s[0],tops):.6f} edge95={ed:.7g} n>edge={beyond[name]}')
                if name!='S':
                    cq=Q(lens)
                    print(f'  {name} rowCV=[{fvec(cq[:,0])}] colCV=[{fvec(cq[:,1])}] max_scaledCV=[{fvec(cq[:,2])}]')
                bands.append(Q(svs)*F)
            r1,p1,h1,r2,p2,h2=registered_spectral(x,s,refs)
            print(f'  REG {k} PRratio={r1:.6f} pS={p1:.6f} H1={int(h1)} max_scaledCV={d:.6f} CVratio={r2:.6f} pP={p2:.6f} H2={int(h2)}')
            print(f'  LOCAL top32_pct={100*alpha[:32].sum():.6f} last32_pct={100*alpha[-32:].sum():.6f} peak_rank={int(alpha.argmax())+1} peak_share={alpha.max():.7g}')
            bands=torch.cat(bands); ui=U.abs().argmax(0); vi=Vh.abs().argmax(1)
            for j in range(len(s)):
                sp.writerow([k,j+1,f'{s[j]:.12g}',f'{e[j]:.12g}',f'{alpha[j]:.12g}',int(ui[j]),int(vi[j])]+[f'{v:.12g}' for v in bands[:,j]])
            stats[k]=dict(h1=h1,h2=h2,pr=float(pr(s)),r1=r1,r2=r2,rank12=rank12,rank6=rank6,
                          stable=float(1/e[0]),tail_pct=float(100*e[-32:].sum()),local_pct=float(100*alpha[-32:].sum()),
                          nS=beyond['S'],nP=beyond['P'],nG=beyond['G'],k90=kmin(.90),k99=kmin(.99))
            progress(f'spectrum {i+1}/{len(TRAIN)} {k}')
    return stats

def couplings(m):
    W=m.W; pairs={}
    for h in HEADS+['pointer']:
        for name,sl in [('prev',slice(0,64)),('now',slice(64,128))]:
            pairs[h+'.'+name]=(W[h+'.q'][sl].T,W[h+'.k'][sl])
        if h!='pointer': pairs[h+'.OV']=(W[h+'.o'],W[h+'.v'])
    assert len(pairs)==14
    print('\nH4 transfer, squared Frobenius gain over signed permutation bridges, unscaled QK. PR of product, not factors.')
    data={}
    for j,(k,(A,B)) in enumerate(pairs.items()):
        d=transfer(A,B,gen(4000+j)); data[k]=d
        print(f"PATH {k} F2={d['real']:.7g} null=[{fvec(d['ref'])}] null_mean_exact={d['theory']:.7g} gain={d['ratio']:.6f} p={d['p']:.6f} PR={d['pr']:.5f} s1={d['sv1']:.6g} H4={int(d['passes'])}")
    return data

def model(m,edits):
    # No in-place changes, and __init__ recomputes both cached lookup tables.
    assert set(edits)<=set(TRAIN)
    return Daughter({**m.W,**edits},{'config':m.c,'vocab':m.vocab},dtype=torch.float64)

def forward(m,ids):
    return torch.cat([m.forward(j) for j in ids.split(CHUNK)])

def trace(m,ids,svd=None):
    # Inputs of the actual matrix multiplies, not the residual at some later point.
    W=m.W; T=ids.shape[1]; x=m.embed[ids]; shares={}; err=0.
    def record(k,h):
        nonlocal err
        if svd is None: return
        U,s,Vh=svd[k]; z=h.reshape(-1,h.shape[-1])
        if k.startswith('output.'):
            proj=z@U; actual=z@W[k]
        else:
            proj=z@Vh.T; actual=z@W[k].T
        e=proj.square().sum(0)*s.square()
        err=max(err,abs(float(e.sum()/actual.square().sum())-1))
        shares[k]=e/e.sum()
    record('input.word',torch.nn.functional.one_hot(ids,384).double())
    record('input.meaning',W['descriptors'].T[ids])
    for l in LAYERS:
        h=rms_norm(x); add=0
        for i in range(2):
            n=f'{l}.heads.{i}'
            for j in 'qkv': record(n+'.'+j,h)
            a=m._scores(h,n,i).softmax(-1)
            z=a@(h@W[n+'.v'].T); record(n+'.o',z)
            add=add+z@W[n+'.o'].T
        x=x+add; h=rms_norm(x); record(l+'.first',h)
        a=(h@W[l+'.first'].T).relu(); record(l+'.second',a)
        x=x+a@W[l+'.second'].T
    h=rms_norm(x)
    for n in ['pointer.q','pointer.k','output.word','output.meaning']: record(n,h)
    scores=h@m.unembed.T+W['bias'][:T]
    both=torch.cat((scores,m._scores(h,'pointer',2)),dim=2).softmax(2)
    p=both[:,:,:384].clone().scatter_add_(2,ids[:,None,:].expand(-1,T,-1),both[:,:,384:])
    return p.log(),shares,err

def gauge(m,ids,orig,stress,sorig):
    # For fixed E = W + M D, subtract (-B D, B) with B = (M - W D^T)(I + D D^T)^-1.
    D=m.W['descriptors']; I=torch.eye(D.shape[0]); inv=torch.linalg.inv(I+D@D.T)
    ds=torch.linalg.svdvals(D)
    print(f'\nDESC s1={ds[0]:.9g} smin={ds[-1]:.9g} rank12={int((ds>ds[0]*1e-12).sum())} rank6={int((ds>ds[0]*1e-6).sum())} rank4={int((ds>ds[0]*1e-4).sum())} bottom8={fvec(ds[-8:])}')
    edits={}; total=0.; removed=0.
    for i,name in enumerate(('input','output')):
        g=gen(6000+i); word=name+'.word'; meaning=name+'.meaning'
        W=m.W[word]; M=m.W[meaning]; L=M-W@D.T; B=L@inv
        edits[word]=W+B@D; edits[meaning]=M-B
        mass=W.square().sum()+M.square().sum(); drop=B.square().sum()+(B@D).square().sum()
        frac=float(drop/mass); total+=float(mass); removed+=float(drop)
        assert abs(float(drop-(L*B).sum()))<1e-9
        assert abs(float((edits[word].square().sum()+edits[meaning].square().sum()+drop)/mass)-1)<1e-12
        assert float((edits[meaning]-edits[word]@D.T).abs().max())<1e-10
        assert float((W+M@D-edits[word]-edits[meaning]@D).abs().max())<1e-10
        vals=[]
        for b in chunks(R):
            perm=perms(W.shape[1],b,g)
            ctrl=M-W.T[perm].mT@D.T
            vals.append(((ctrl@inv)*ctrl).sum((1,2))/mass)
        z=torch.cat(vals)
        print(f'GAUGE {name} directions={B.numel()} removed_F2={drop:.9f} orig_F2={mass:.9f} removed_pct={100*frac:.6f} shuffled_pct=[{fvec(100*Q(z),".6f")}] pLow={hitp(frac,z,False):.6f} pHigh={hitp(frac,z):.6f} complement_pct={100*(1-frac):.6f}')
    x=model(m,edits)
    gap=max(float((forward(x,ids)-orig).abs().max()),float((forward(x,stress)-sorig).abs().max()))
    neural=sum(float(m.W[k].square().sum()) for k in TRAIN)
    print(f'GATE gauge all input/output directions={2*D.shape[0]**2} total_pair_parameters={sum(m.W[k].numel() for k in edits)} removed_pair_pct={100*removed/total:.6f} removed_all_pct={100*removed/neural:.6f} max_abs_logp={gap:.3e}')
    assert gap<1e-9

def svd_checks(m):
    svd={}; rec=0; ene=0; gap=0
    for k in TRAIN:
        x=m.W[k]; U,s,Vh=torch.linalg.svd(x,full_matrices=False)
        assert s.shape==(128,) and torch.isfinite(s).all()
        svd[k]=(U,s,Vh)
        rec=max(rec,float(((U*s)@Vh-x).abs().max()))
        ene=max(ene,abs(float(s.square().sum()/x.square().sum())-1))
        gap=max(gap,abs(float(pr(s)/grampr(x))-1))
    print(f'GATE SVD max_abs_reconstruction={rec:.3e} max_rel_F2={ene:.3e} max_rel_PR={gap:.3e}')
    assert max(rec,ene,gap)<1e-10
    return svd

def data(m,svd):
    ritual=poem(m,20261225)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf-8')
    print('Ritual stock seed=20261225 temp=0.85 n=80',repr(ritual))
    controls=torch.randperm(384,generator=gen(7000)).reshape(3,128)
    stress_lp=forward(m,controls)
    err=float((trace(m,controls)[0]-stress_lp).abs().max())
    broken=model(m,{'pointer.q':torch.zeros_like(m.W['pointer.q'])})
    fail=float((forward(broken,controls)-stress_lp).abs().max())
    print(f'GATE 3x128 vocabulary stress trace max_abs_logp={err:.3e} broken_pointer={fail:.3e}')
    assert err<1e-9 and fail>1e-6
    text=[]
    for i in range(1,1+NPOEM):
        t=poem(m,SEED+i,n=80,temperature=TEMP,prompt='~')
        assert t[0]=='~' and len(t)==81 and '＊' not in t and m.decode(m.encode(t))==t
        text.append(t)
        if i%24==0: progress(f'poems {i}/{NPOEM}')
    ids=torch.tensor([m.encode(t[:-1]) for t in text]); orig=forward(m,ids)
    print(f'CORPUS poems={len(text)} seeds={SEED+1}..{SEED+NPOEM} temp={TEMP} steps={ids.numel()} length={ids.shape[1]} distinct_ids={ids.unique().numel()} concat_sha256={hashlib.sha256("".join(text).encode()).hexdigest()}')
    traced,local,le=trace(m,ids,svd)
    assert set(local)==set(TRAIN)
    err=float((traced-orig).abs().max()); del traced
    rebuilt=model(m,{k:(u*s)@vh for k,(u,s,vh) in svd.items()})
    re=max(float((forward(rebuilt,ids)-orig).abs().max()),float((forward(rebuilt,controls)-stress_lp).abs().max()))
    print(f'GATE poem trace max_abs_logp={err:.3e} local_rel_energy={le:.3e} full_SVD_rebuild_max_abs_logp={re:.3e}')
    assert max(err,le,re)<1e-9
    gauge(m,ids,orig,controls,stress_lp)
    return ids,orig,controls,stress_lp,local

def mode(svd,k,sl):
    U,s,Vh=svd[k]
    return (U[:,sl]*s[sl])@Vh[sl,:]

def intervention_scan(m,svd,stats,ids,orig,controls,stress_lp):
    print('\nH3 stock || edited raw KL nats per step, 384-way after copy. Bootstrap percentiles resample 96 poems; positions p95,p99,max; splits are first/last 48. SVD rank 1..128.')
    bootstrap=torch.randint(len(ids),(2000,len(ids)),generator=gen(8000))
    p0=orig.exp(); ps=stress_lp.exp(); maxmass=0.; mincost=1.; maxspec=0.
    def measure(z,stress=False):
        nonlocal maxmass,mincost
        X,lp,p=(controls,stress_lp,ps) if stress else (ids,orig,p0)
        costs=[]
        for start in range(0,len(X),CHUNK):
            sl=slice(start,start+CHUNK)
            pred=z.forward(X[sl]); d=(p[sl]*(lp[sl]-pred)).sum(-1)
            assert torch.isfinite(pred).all() and torch.isfinite(d).all()
            maxmass=max(maxmass,float((pred.exp().sum(-1)-1).abs().max()))
            mincost=min(mincost,float(d.min()))
            costs.append(d)
        return torch.cat(costs)
    def summary(cost):
        a=cost.mean(1); b=Q(a[bootstrap].mean(1),(.025,.975))
        return (float(a.mean()),float(b[0]),float(b[1]),float(a[:48].mean()),float(a[48:].mean()),
                *Q(cost.flatten(),(.95,.99,1.)).tolist())
    def format_cost(s):
        return f'mean={s[0]:.9f} CI95=[{s[1]:.9f},{s[2]:.9f}] halves={s[3]:.9f},{s[4]:.9f} p95,p99,max={s[5]:.9f},{s[6]:.9f},{s[7]:.9f}'
    assert float(measure(model(m,{})).abs().max())<1e-12
    joint={}
    allF=sum(float(m.W[k].square().sum()) for k in TRAIN)
    with open('cuts.tsv','w') as file,open('poem_costs.tsv','w') as pc:
        out=csv.writer(file,delimiter='\t',lineterminator='\n'); out.writerow(['matrix','cut','mean','lo95','hi95','first','last','p95','p99','max','stress'])
        costs=csv.writer(pc,delimiter='\t',lineterminator='\n'); costs.writerow(['matrix','cut']+[str(SEED+j) for j in range(1,len(ids)+1)])
        def evaluate(key,edit,lab,stress=False):
            z=model(m,edit); c=measure(z); sm=summary(c)
            s=float(measure(z,True).mean()) if stress else ''
            out.writerow([key,lab,*sm,s]); costs.writerow([key,lab,*c.mean(1).tolist()]); return sm,s
        for r in [1,4,8,16,32,48,64]:
            edit={k:m.W[k]-mode(svd,k,slice(-r,None)) for k in TRAIN}
            sm,t=evaluate('ALL',edit,'last'+str(r),True); joint[r]=sm[0]
            loss=sum(float((edit[k]-m.W[k]).square().sum()) for k in edit)/allF
            print(f'JOINT last={r} retained={128-r} modes_removed={26*r} weightF2_pct={100*loss:.6f} {format_cost(sm)} stress={t:.9f}')
        progress('joint edits complete')
        for i,k in enumerate(TRAIN):
            original=m.W[k]; U,s,Vh=svd[k]; cut=mode(svd,k,slice(-32,None))
            sm,t=evaluate(k,{k:original-cut},'last32',True)
            top=evaluate(k,{k:original-mode(svd,k,slice(32))},'first32')[0][0]
            bands=[]
            for j in range(0,128,16):
                band=mode(svd,k,slice(j,j+16))
                bands.append(evaluate(k,{k:original-band},f'{j+1}:{j+16}')[0][0])
            rd=[]; eq=[]; rg=gen(9000+i); eg=gen(10000+i)
            for j in range(8):
                sel=torch.randperm(len(s),generator=rg)[:32]
                rm=mode(svd,k,sel); rd.append(evaluate(k,{k:original-rm},f'random{j}')[0][0])
                a,b=cut.shape
                pert=cut[torch.randperm(a,generator=eg)][:,torch.randperm(b,generator=eg)]*signs((a,1),eg)*signs((1,b),eg)
                ss=torch.linalg.svdvals(pert); maxspec=max(maxspec,float((ss[:32]-s[-32:]).abs().max()),float(ss[32:].max()))
                eq.append(evaluate(k,{k:original-pert},f'equal_spectrum{j}')[0][0])
            med=float(Q(torch.tensor(rd))[1]); emed=float(Q(torch.tensor(eq))[1]); ratio=sm[0]/med; eqratio=sm[0]/emed
            ok=sm[0]<=.001 and ratio<=.25 and med>.001
            stats[k].update(tail=sm[0],lo=sm[1],hi=sm[2],first=sm[3],last=sm[4],p99=sm[6],worst=sm[7],stress=t,rand=med,ratio=ratio,
                            eq=emed,eqratio=eqratio,h3=ok,head=top,best_band=1+bands.index(min(bands))*16)
            print(f'TAIL {k} {format_cost(sm)} stress={t:.9f} top32={top:.9f} random32={med:.9f} ratio={ratio:.6f} equal32={emed:.9f} eqratio={eqratio:.6f} H3={int(ok)}')
            print('  KL 16-mode bands [1:16 ... 113:128]=',fvec(bands,'.9f'))
            print('  random32=',fvec(rd,'.9f'),' equal_spectrum=',fvec(eq,'.9f'))
            progress(f'cuts {i+1}/{len(TRAIN)} {k}')
    print(f'GATE intervention max_prob_mass_err={maxmass:.3e} min_KL={mincost:.3e} max_abs_control_spectrum_err={maxspec:.3e}')
    assert maxmass<1e-10 and mincost>-1e-10 and maxspec<1e-10
    return joint

def report(stats,paths,joint):
    with open('atlas.tsv','w') as f:
        writer=csv.DictWriter(f,fieldnames=['matrix']+list(stats[TRAIN[0]].keys()),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for k,d in stats.items(): writer.writerow(dict(matrix=k,**d))
    print('\nSUMMARY 26 matrices. MC draws=1999; S,P cutoffs 0.05/26, bridge 0.05/14. p floor=0.000500. p counts are within-family. PRratio<=0.80 CVratio>=1.30 tail<=0.001 AND <=0.25*random AND random>0.001 gain>=1.25.')
    counts=[]
    for i in range(1,4):
        good=[k for k,d in stats.items() if d['h'+str(i)]]; counts.append(len(good))
        print(f'H{i} {len(good)}/26 pass:',', '.join(good) or 'none')
        print(f'H{i} {26-len(good)}/26 miss:',', '.join(k for k in TRAIN if k not in good) or 'none')
    c=sum(d['passes'] for d in paths.values()); counts.append(c)
    print(f'H4 {c}/14 pass:',', '.join(k for k,d in paths.items() if d['passes']) or 'none')
    print(f'H4 {14-c}/14 miss:',', '.join(k for k,d in paths.items() if not d['passes']) or 'none')
    bars=[13,13,13,7]; n=sum(k>=bar for k,bar in zip(counts,bars))
    for field in ['pr','r1','r2','rank12','rank6','stable','k90','k99','nG','nP','nS','tail_pct','local_pct','tail','rand','ratio','eq','eqratio','stress','head']:
        z=torch.tensor([float(d[field]) for d in stats.values()]); lo,mid,hi=Q(z,(0,.5,1))
        print(f'RANGE {field} min={lo:.9f} ({TRAIN[int(z.argmin())]}) median={mid:.9f} max={hi:.9f} ({TRAIN[int(z.argmax())]})')
    for field in ['nG','nP','nS','rank12','rank6']:
        print(field, 'sum=',sum(d[field] for d in stats.values()), 'of',26*128,'fullrank=',sum(d[field]==128 for d in stats.values()),'nonzero=',sum(d[field]>0 for d in stats.values()))
    for label,func in [('both H1+H2',lambda d:d['h1'] and d['h2']),('tail absolute',lambda d:d['tail']<=.001),('tail hi95',lambda d:d['hi']<=.001),
        ('H3 hi95 also',lambda d:d['h3'] and d['hi']<=.001),('H3 both halves also',lambda d:d['h3'] and max(d['first'],d['last'])<=.001),
        ('tail<=quarter_random',lambda d:d['ratio']<=.25),('power random>.001',lambda d:d['rand']>.001),('head>.001',lambda d:d['head']>.001),
        ('tail<equal_spectrum',lambda d:d['eqratio']<1),('tail<=quarter_equal_spectrum',lambda d:d['eqratio']<=.25),
        ('H3 also stress<=.001',lambda d:d['h3'] and d['stress']<=.001),('cheapest16_is_last',lambda d:d['best_band']==113)]:
        ks=[k for k,d in stats.items() if func(d)]
        print(f'CHECK {label} {len(ks)}/26',', '.join(ks if len(ks)<14 else ['except']+[k for k in TRAIN if k not in ks]))
    print('JOINT tested cut sizes with mean<=0.001:',[r for r,v in joint.items() if v<=.001])
    for suff in ['prev','now','OV']:
        sub=[v for k,v in paths.items() if k.endswith('.'+suff)]
        print(f'PATH group {suff} {sum(v["passes"] for v in sub)}/{len(sub)} gains={fvec([d["ratio"] for d in sub],".6f")}')
    verdict='SUPPORTED' if n==4 else 'PARTIALLY SUPPORTED' if n else 'REFUTED' if any(counts) else 'NO STRUCTURE'
    print(f'VERDICT {verdict} {n}/4 counts={counts} bars={bars}')

def main():
    global torch,Daughter,rms_norm,poem
    print(f'D96 weight spectra | Daughter EIM-1 | step 400 | {RUN} | 2026-12-25')
    print('PREREG sha256 start',sha('PREREG.md'),'script sha256',sha('analyze.py'))
    initial=sha('PREREG.md')
    import torch
    from common import load,poem,WDIR,Daughter
    from daughter import rms_norm
    torch.set_grad_enabled(False); torch.set_num_interop_threads(1); torch.set_default_dtype(torch.float64)
    weightfile=Path(WDIR)/'model.safetensors'
    print('weights sha256 start',sha(weightfile)); assert sha(weightfile)==EXPECTED
    print('config sha256',sha(Path(WDIR)/'config.json'),'daughter.py sha256',sha(Path(sys.modules['daughter'].__file__)))
    try:
        m=load(threads=1)
    except Exception as err:
        print('blocked: model load failure',repr(err)); raise
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'CPU only')
    assert torch.get_num_threads()==1 and all(v.device.type=='cpu' and v.dtype==torch.float64 for v in m.W.values())
    W=m.W; backup={k:v.clone() for k,v in W.items()}
    assert set(W)==set(TRAIN)|FROZEN and len(set(TRAIN))==26 and len(W)==31
    tr=sum(W[k].numel() for k in TRAIN); total=sum(v.numel() for v in W.values())
    assert tr==491520 and total==638976
    print(f'GATE {len(TRAIN)}/{len(W)} trained matrices {tr} of {total} (491,520 of 638,976), {total-tr} frozen {sorted(FROZEN)} per D15. 24 square 128x128 and 2 wide 128x384.')
    anchor=float(grampr((m.embed-m.embed.mean(0)).T)); print(f'GATE D07 centred composed dictionary PR={anchor:.7f} anchor={anchor:.1f}'); assert round(anchor,1)==42.3
    svd=svd_checks(m); progress('load and SVD gates done')
    ids,orig,controls_x,stress_lp,local=data(m,svd); progress('data, trace and gauge gates done')
    paths=couplings(m); controls(); progress('controls and path scan done')
    stats=spectral_scan(m,svd,local)
    joint=intervention_scan(m,svd,stats,ids,orig,controls_x,stress_lp)
    assert all(torch.equal(backup[k],v) for k,v in W.items()) and torch.equal(forward(m,ids),orig)
    print('GATE tensor and stock-forward exact checks PASS')
    report(stats,paths,joint)
    print('PREREG sha256 end',sha('PREREG.md')); assert sha('PREREG.md')==initial
    for p in ['spectra.tsv','norms.tsv','atlas.tsv','cuts.tsv','poem_costs.tsv','poem.txt']:
        print('artifact',p,'rows_including_header',len(Path(p).read_text().splitlines()),'sha256',sha(p))
    print('weights sha256 end',sha(weightfile)); assert sha(weightfile)==EXPECTED
    print('GATES ALL PASS | read-only stock | elapsed %.2f s' % (time.monotonic()-START))

if __name__=='__main__':
    with open('output.txt','w',buffering=1,encoding='utf-8') as log, contextlib.redirect_stdout(log):
        try:
            main()
        except Exception:
            traceback.print_exc(file=log)
            raise
    progress('analysis complete')
