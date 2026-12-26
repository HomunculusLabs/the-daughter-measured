"""D75: L1H1 atlas. Run in this directory with campaign dpy analyze.py.
CPU inference only. No shared files written. See PREREG.md for tests and prior findings.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, math, time, os, csv
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace as NS
import torch as t
import torch.nn.functional as fn
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.common import WDIR, load, poem
from daughter import Daughter, rms_norm as norm

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
STEMS=['~今夜月明\n花落了。我愛你','~春風吹過\n雨聲輕。聽見了','~梨花白雪\n夢中人。問君歸',
       '~秋葉微冷\n燈影深。你的名','~明月照窗\n舊歌聲。我唱你','~山色清寒\n水長流。不相忘',
       '~昨夜星光\n雲滿天。等待你','~知音何處\n琴弦響。又逢君','~紅袖清香\n酒微醉。笑看花',
       '~青枝白雪\n寒霜落。念故人','~江上小舟\n煙雨微。思念你','~長夜未醒\n螢火亮。喚你的']
IMAGES='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
PERSONS='我你妳君'
HEADS=[f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]
A0,A1,B0,H=HEADS
P='pointer'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CSHA='36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'
GEN0=7500001
PRIME0=7510001
N=2048
R=2000
CLOCK=time.monotonic()
checks=[]

def tick(s): print(f'\n== {s}  elapsed={time.monotonic()-CLOCK:.1f}s ==',flush=True)
def check(name,ok,detail=''):
    print('GATE',name,'PASS' if ok else 'FAIL',detail,flush=True)
    assert ok,name
    checks.append(name)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(label):
    a,b,c=(sha(Path(WDIR)/'model.safetensors'),sha(Path(WDIR)/'config.json'),sha('PREREG.md'))
    print(label,'weights sha256',a,'\n',label,'config sha256',b,'\n',label,'PREREG sha256',c)
    check(label+' hashes',a==SHA and b==CSHA)
    return a,b,c

def nice(c): return c.replace('\n','⏎').replace(' ','␣')
def ch(i): return nice(m.vocab[int(i)])
def ids(texts):
    out=t.tensor([m.encode(z) for z in texts],dtype=t.long)
    assert not (out==1).any()
    return out

def lookup(s): return t.tensor([c in s for c in m.vocab])
def scalar(x): return float(x.mean())
def top(z,k=5):
    def vals(tensor):
        return ' '.join(f'{ch(i)}:{float(z[i]):+.5f}' for i in tensor)
    return vals(z.topk(k).indices)+' | '+vals((-z).topk(k).indices)

def ci(x,den=None,scale=1.):
    # One value per independent cluster, never one row per token here.
    x=x.double().flatten(); n=x.numel(); assert n>=2
    g=t.Generator().manual_seed(7501225)
    den=t.ones_like(x) if den is None else den.double().flatten()
    bs=[]
    for i in range(0,R,250):
        a=t.randint(n,(min(R-i,250),n),generator=g)
        bs.append(x[a].sum(1)/den[a].sum(1))
    lo,hi=t.quantile(t.cat(bs),t.tensor([.025,.975])).tolist()
    return tuple(float(v)*scale for v in (x.sum()/den.sum(),lo,hi))

def fmt(b): return '%+.5f [%+.5f,%+.5f]'%b
def est(x,den=None,scale=1.): return fmt(ci(x,den,scale))
def tv(a,b): return (a-b).abs().sum(-1)*.5
def kl(a,b): return (a*(a.log()-b.log())).sum(-1)
def gap(z): return z[...,NL]-z[...,TI]
def lod(p): return gap(p.log())
def shift(k): return t.cat((fn.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)
def mlp(x,l=1):
    act=(norm(x) @ W[f'layers.{l}.first'].T).relu()
    return act,act @ W[f'layers.{l}.second'].T

def score(q,k,i):
    T=k.shape[1]
    s=q @ k.transpose(1,2)/math.sqrt(128)+W[f'position.{i}'][:T,:T]
    return s.masked_fill(t.ones(T,T,dtype=t.bool).triu(1),-t.inf)

def read(x,name,i):
    q=x @ W[name+'.q'].T
    kr=x @ W[name+'.k'].T
    k=shift(kr); v=x @ W[name+'.v'].T
    a=score(q,k,i).softmax(-1)
    return NS(q=q,k=k,kr=kr,a=a,v=v,out=a @ v @ W[name+'.o'].T)

def trace(I):
    e=m.embed[I]; x=norm(e)
    f=read(x,A0,0); s=read(x,A1,1)
    a0=e+(f.out+s.out); _,u=mlp(a0,0); r=a0+u
    b=read(norm(r),B0,0); h=read(norm(r),H,1)
    return NS(I=I,e=e,f=f,s=s,u=u,r=r,b=b,h=h)

def finish(d,h=None,b=None,fixed=None):
    # h,b are complete time series of head writes, including changed pointer keys.
    x=d.r+((d.b.out if b is None else b)+(d.h.out if h is None else h))
    act,mu=mlp(x)
    y=norm(x+(mu if fixed is None else fixed))
    z=y @ m.unembed.T + W['bias'][:x.shape[1]]
    pq=y @ W[P+'.q'].T; pk=shift(y @ W[P+'.k'].T)
    ps=score(pq,pk,2)
    joint=t.cat([z,ps],-1).softmax(-1)
    ptr=joint[...,384:]; g=ptr.sum(-1)
    p=joint[...,:384].scatter_add(-1,d.I[:,None].expand_as(ptr),ptr)
    return NS(p=p,z=z,v=z.softmax(-1),ptr=ptr,g=g,ps=ps,mu=mu,act=act,pq=pq)

def last_att(q,k,i=1):
    # q = B,D, k = B,T,D
    T=k.size(1)
    return ((q[:,None] @ k.transpose(1,2)).squeeze(1)/math.sqrt(128)+W[f'position.{i}'][T-1,:T]).softmax(-1)

def write(a,v,h=H): return (a[:,None] @ v).squeeze(1) @ W[h+'.o'].T

def last(d,h,b=None):
    # Query interventions only change current row; all earlier states remain stock.
    z=d.h.out.clone(); z[:,-1]=h
    y=finish(d,z,b)
    return NS(p=y.p[:,-1].clone(),z=y.z[:,-1].clone(),v=y.v[:,-1].clone(),g=y.g[:,-1].clone(),ptr=y.ptr[:,-1].clone())

def generate(seeds,pre,n,off=False):
    # Incremental K/V cache like the lane's D47; independent stock RNGs, temperature and mask.
    assert len(seeds)==len(pre) and len({len(p) for p in pre})==1
    b=len(seeds); start=len(pre[0]); T=start+n-1; assert T<=128
    I=t.empty((b,T+1),dtype=t.long); I[:,:start]=ids(pre)
    gens=[t.Generator().manual_seed(z) for z in seeds]
    names=HEADS+[P]; ks={x:t.empty(b,T,128) for x in names}; vs={x:t.empty(b,T,128) for x in HEADS}
    prev={x:t.zeros(b,64) for x in names}
    def qk(name,x,i):
        q=x @ W[name+'.q'].T; k=x @ W[name+'.k'].T
        ks[name][:,j,:64]=prev[name]; ks[name][:,j,64:]=k[:,64:]; prev[name]=k[:,:64]
        return (ks[name][:,:j+1] @ q[:,:,None]).squeeze(-1)/math.sqrt(128)+W[f'position.{i}'][j,:j+1]
    for j in range(T):
        x=m.embed[I[:,j]]
        for l,pair in enumerate(((A0,A1),(B0,H))):
            u=norm(x); add=0
            for i,name in enumerate(pair):
                if off and name==H: continue
                a=qk(name,u,i).softmax(-1); vs[name][:,j]=u @ W[name+'.v'].T
                add=add+write(a,vs[name][:,:j+1],name)
            x=x+add
            x=x+mlp(x,l)[1]
        x=norm(x); ps=qk(P,x,2)
        if j<start-1: continue
        z=x @ m.unembed.T + W['bias'][j]
        both=t.cat([z,ps],-1).softmax(-1)
        p=both[:,:384].scatter_add(1,I[:,:j+1],both[:,384:]); p[:,1]=0.
        pr=(p.log()/.85).softmax(-1)
        I[:,j+1]=t.stack([t.multinomial(row,1,generator=g)[0] for row,g in zip(pr,gens)])
    return I

def batch(first,num,n=80,off=False,pre=None):
    pre=pre or ['~']*num
    return t.cat([generate(range(first+i,first+min(num,i+64)),pre[i:i+64],n,off) for i in range(0,num,64)])

def zeros_model():
    wc=dict(W); wc[H+'.o']=t.zeros_like(wc[H+'.o'])
    return Daughter(wc,{'config':m.c,'vocab':m.vocab})

def anchor():
    tick('D44 continuity and instrument gates')
    s=m.W['descriptors'][:,m.encode('~。\n？！')]; check('shared sign descriptors',bool((s==s[:,:1]).all()))
    Z=zeros_model()
    old=batch(1,200)
    match=[m.decode(old[i].tolist())==poem(m,i+1) for i in [0,1,2,199]]
    for off,model in [(True,Z),(False,m)]:
        prompts=[STEMS[i].split('。')[0]+'。'+sign for i,sign in enumerate(('~','\n'))]
        test=generate([PRIME0,PRIME0+1],prompts,64,off)
        match.extend([model.generate(p,64,.85,PRIME0+j)==m.decode(test[j].tolist()) for j,p in enumerate(prompts)])
    check('incremental vs stock and in-memory zero-O',all(match),f'{sum(match)}/{len(match)} exact')
    I=old[:6,:80]; d=trace(I); y=finish(d); o=finish(d,0.); cache={}; truth=m.forward(I,cache)
    for name,a,b in [('logp',y.p.log(),truth),('copy',y.ptr,cache['copy']),('attention',d.h.a,cache[H]),
                     ('off',o.p.log(),Z.forward(I)),('row stochastic',d.h.a.sum(-1),t.ones_like(I)),
                     ('no future',d.h.a.triu(1),0.),('probability',y.p.sum(-1),t.ones_like(I)),
                     ('ablation final step',o.p[:,-1],Z.forward(I)[:,-1].exp())]:
        err=float((a-b).abs().max()); check(name,err<1e-10,f'maxerr={err:.3e}')
    sq=[]; diff=[]
    for I in old[:,:80].split(32):
        d=trace(I); y=finish(d); o=finish(d,0.)
        sq.append(d.h.q.square().sum(-1)); diff.append((o.p-y.p)[I==DOT][:,[TI,NL]])
    ref=t.cat(sq).mean().sqrt(); kd=t.cat(diff).mean(0)*100
    delta=[]
    for pre in (STEMS,[p+'。' for p in STEMS]):
        qq=[trace(ids([p+sign for p in pre])).h.q[:,-1] for sign in ('~','。')]
        delta.append(qq[0]-qq[1])
    dq=t.cat(delta); r=dq.norm(dim=-1).mean()/ref
    print(f'D44 Family A n={len(dq)} seeds=1..200 rms={ref:.4f} mean_norm={dq.norm(dim=-1).mean():.4f} r_q={r:.4f} n_after_。={len(t.cat(diff))} off-stock ΔP(~)={kd[0]:+.2f}pp ΔP(⏎)={kd[1]:+.2f}pp')
    check('D44 preregistered anchor',f'{r:.4f}'=='1.1897' and f'{kd[0]:+.2f}'=='+2.00' and f'{kd[1]:+.2f}'=='-1.37')
    return dq.mean(0)

def merge(ds): return {k:t.cat([d[k] for d in ds]) for k in ds[0]}

def test_A(corpus,ref):
    tick('A | query transplant at t=40 (no change in K, V, residual, token or other heads)')
    dirs=fn.normalize(t.randn(128,128,generator=t.Generator().manual_seed(7501)),dim=1)
    rows=[]; dr=[]; random_sums=t.zeros(128); same=[]
    for I in corpus.split(32):
        page=I[:,:41].clone(); page[:,-1]=DOT; d=trace(page)
        page=page.clone(); page[:,-1]=TI; e=trace(page)
        page=page.clone(); page[:,-1]=NL; f=trace(page)
        a=d.h.a[:,-1]; q=d.h.q[:,-1]; qt=e.h.q[:,-1]; qn=f.h.q[:,-1]; dq=qt-q
        dr.append(dq); same.append(q); mask=(page==TI)|(page==NL); mask[:,-1]=False
        k=d.h.k; v=d.h.v; s=last(d,d.h.out[:,-1]); tlast=last(e,e.h.out[:,-1])
        # One coherent random direction across all pages per repetition.
        qr=q[:,None]+dq.norm(dim=1)[:,None,None]*dirs[None]
        ar=(qr @ k.transpose(1,2)/math.sqrt(128)+W['position.1'][40,:41]).softmax(-1)
        random_sums+=((a[:,None]-ar)*mask[:,None]).sum((0,2))
        D={}
        for name,r in [('dot',q),('to~',qt),('prevHalf',t.cat((qt[:,:64],q[:,64:]),1)),
                       ('currHalf',t.cat((q[:,:64],qt[:,64:]),1)),('toNL',qn),('otherDot',q.roll(1,0)),
                       ('tilde',qt),('toDot',q)]:
            rev=name in ('tilde','toDot'); u=e if rev else d; base=tlast if rev else s
            at=last_att(r,u.h.k); h=write(at,u.h.v); y=last(u,h)
            D[name]=t.stack([(at*mask).sum(1),at[:,-1],(at*(u.I==DOT))[:,:-1].sum(1),
                             tv(at,u.h.a[:,-1]),tv(y.p,base.p),tv(y.v,base.v),
                             y.p[:,NL],y.p[:,TI],y.g, gap(y.z),lod(y.p),
                             (h-u.h.out[:,-1]).norm(dim=-1)],dim=1)
        rows.append(D)
    D=merge(rows); dq=t.cat(dr); q=t.cat(same); mean=dq.mean(0); u=mean/mean.norm()
    print(f'prefixes={len(q)} forced 。→~ mean_norm={dq.norm(dim=1).mean():.5f} mean_axis_norm={mean.norm():.5f} cos(D44)={fn.cosine_similarity(mean,ref,dim=0):.6f} coherence={mean.norm()/dq.norm(dim=1).mean():.5f} prev_axis_energy={u[:64].square().sum():.5f}')
    print('base dot, last two rows reverse (base tilde); otherDot=next donor cyclic within block\nquery past{~,⏎} self past。 TVatt TVout TVvoc P⏎ P~ Pcopy logratioVoc logratioMix ||Δwrite||')
    for name,M in D.items(): print(name,' '.join('%.5f'%float(z) for z in M.mean(0)))
    drop=D['dot'][:,0]-D['to~'][:,0]; c=ci(drop); rel=ci(drop,D['dot'][:,0]); ctl=random_sums/len(q); p95=float(ctl.quantile(.95))
    print(f'A paired attention drop={fmt(c)} fraction_of_baseline={fmt(rel)}; 128 equal-length isotropic directions mean={ctl.mean():+.5f} p95={p95:+.5f} max={ctl.max():+.5f}; drop vs otherDot={est(D["otherDot"][:,0]-D["to~"][:,0])}')
    print('A downstream dot→tilde-query only ΔlogratioVoc=',est(D['to~'][:,9]-D['dot'][:,9]),'ΔlogratioMix=',est(D['to~'][:,10]-D['dot'][:,10]))
    passed=rel[0]>=.40 and c[1]>0 and c[0]>p95
    print('A', 'PASS' if passed else 'FAIL','bars: fraction >=0.40, positive drop CI, exceeds p95')
    return passed,mean

def fixed_F(base,write_,freeze=False):
    x=base.r[:,-1]+(base.b.out[:,-1]+write_)
    if freeze: mu=mlp(base.r[:,-1]+(base.b.out[:,-1]+base.h.out[:,-1]))[1]
    else: mu=mlp(x)[1]
    return norm(x+mu) @ (m.unembed[NL]-m.unembed[TI]) + gap(W['bias'][base.I.size(1)-1])

def patches(d,j):
    # d[0] = ~, d[1] = newline. Keep non-head paths rooted in each independently.
    contrasts={}; corner=[]; freeze=[]
    def F(h,fixed=False): return t.stack([fixed_F(b,h,fixed) for b in d],dim=1)
    for mask in range(16):
        q=d[mask&1].h.q[:,-1]; k=d[(mask>>1)&1].h.k
        v=d[(mask>>3)&1].h.v.clone(); v[:,j]=d[(mask>>2)&1].h.v[:,j]
        h=write(last_att(q,k),v)
        if mask in (0,15): corner.append(h); freeze.append(F(h,True))
        contrasts[mask]=F(h)
    D={'H':contrasts[15]-contrasts[0], 'H_frozenMLP':freeze[1]-freeze[0]}
    for i,name in enumerate(('Q','K','Vmarker','Vrest')):
        D[name]=sum((contrasts[a|(1<<i)]-contrasts[a])/(4*math.comb(3,a.bit_count()))
                     for a in range(16) if not (a>>i)&1)
    # One-at-a-time edge transfers, average of forward and backward switches.
    for kind in ('shamV','VmarkOnly','KjCurrent','KjNext','KjBoth','KjVj','Qonly'):
        tot=0.
        for b in (0,1):
            a=d[b].h; other=d[1-b].h
            k=a.k.clone(); v=a.v.clone(); q=a.q[:,-1]
            if kind=='shamV': v[:,j-1]=other.v[:,j-1]
            if kind in ('VmarkOnly','KjVj'): v[:,j]=other.v[:,j]
            if kind in ('KjCurrent','KjBoth','KjVj'): k[:,j,64:]=other.k[:,j,64:]
            if kind in ('KjNext','KjBoth','KjVj'): k[:,j+1,:64]=other.k[:,j+1,:64]
            if kind=='Qonly': q=other.q[:,-1]
            h=write(last_att(q,k),v)
            tot=tot+(.5-b)*(F(h)-contrasts[b*15])
        D[kind]=tot
    err=max(float((corner[b]-d[b].h.out[:,-1]).abs().max()) for b in (0,1))
    D['err']=t.full_like(D['H'],err)
    return D

def frame_batch(words,k,extra=False):
    n=len(words); j=10
    def col(i): return t.full((n,1),i,dtype=t.long)
    ds=[]; pack=[]
    for sign in (TI,NL):
        I=t.cat((col(TI),words[:,:8],col(DOT),col(sign),words[:,8:8+k],col(DOT)),1)
        assert (I[:,j]==sign).all()
        d=trace(I); ds.append(d)
        It=I.clone(); It[:,-1]=TI; qt=trace(It).h.q[:,-1]
        a=d.h.a[:,-1]; cut=a.clone(); cut[:,j]=0.; cut/=cut.sum(1,keepdim=True)
        aq=last_att(qt,d.h.k)
        st=finish(d); base=finish(d,0.); sib=finish(d,b=0.)
        Z={}
        for name,o in [('stock',st),('off',base),('offH0',sib),('linkCut',last(d,write(cut,d.h.v))),
                       ('asTildeQ',last(d,write(aq,d.h.v)))]:
            def row(f): return f[:,-1] if f.ndim==3 else f
            p=row(o.p); v=row(o.v); z=row(o.z)
            Z[name]=t.stack((gap(z),lod(p),v[:,NL],v[:,TI],p[:,NL],p[:,TI],
                             row(o.ptr).sum(-1),row(o.ptr)[:,j]),1)
        Z['att']=t.stack([a[:,j],a[:,j+1],aq[:,j],d.b.a[:,-1,j],a[:,-1],
                          ((st.ps[:,-1]-st.ps[:,-1].logsumexp(1,keepdim=True)).exp())[:,j]],1)
        # Fix either the pointer logits or vocabulary logits to stock: both keep the joint normalizer live.
        for key,z,ps in [('vocabLogitsOff',base.z[:,-1],st.ps[:,-1]),('ptrLogitsOff',st.z[:,-1],base.ps[:,-1])]:
            both=t.cat([z,ps],1).softmax(1)
            Z[key]=lod(both[:,:384].scatter_add(1,I,both[:,384:]))
        pack.append(Z)
    both={x:t.stack([b[x] for b in pack],1) for x in pack[0]}
    if extra: both.update({'C.'+x:v for x,v in patches(ds,j).items()})
    return both

def test_BC(corpus):
    tick('B/C | within-frame format × head; fixed lexical slots; endpoint final 。')
    words=[p[WORD[p]] for p in corpus[:1024]]
    words=t.stack([v[:24] for v in words if len(v)>=24]); print(f'frames={len(words)} excluded={1024-len(words)} marker j=10 primary k=5')
    print('example lexical material:',nice(m.decode(words[0].tolist())))
    for k in (3,5,8,16):
        D=merge([frame_batch(batch,k,k==5) for batch in words.split(32)])
        print(f'\nspan k={k} prefix slots: ~ + 8w + 。 + X + {k}w + 。')
        print('X  attn X   attn X+1   attn X as~Q   L1H0 X   attn self  PTR(cond) X')
        for i,a in enumerate(D['att'].mean(0)): print('~⏎'[i],' '.join('%.5f'%z for z in a))
        def G(name,i): return D[name][:,1,i]-D[name][:,0,i]
        print('mode X Fvoc Fmix v(⏎) v(~) p(⏎) p(~) copy copyAtX')
        for name in ('stock','off','offH0','linkCut','asTildeQ'):
            for i,a in enumerate(D[name].mean(0)):
                print(name,'~⏎'[i],' '.join('%.5f'%z for z in a))
            print(f'k={k} {name} Gvoc={G(name,0).mean():+.5f} Gmix={G(name,1).mean():+.5f}',end=' ')
            if name!='stock': print(f'stock-minus-{name} ΔGvoc={est(G("stock",0)-G(name,0))} ΔGmix={est(G("stock",1)-G(name,1))}')
            else: print()
        for key in ['vocabLogitsOff','ptrLogitsOff']:
            print(f'k={k} {key} ΔGmix={est(G("stock",1)-(D[key][:,1]-D[key][:,0]))}')
        print(f'k={k} effect after ⏎ on P(⏎), stock-off pp: voc={est(D["stock"][:,1,2]-D["off"][:,1,2],scale=100)} mixed={est(D["stock"][:,1,4]-D["off"][:,1,4],scale=100)}')
        if k!=5: continue
        B=ci(G('stock',0)-G('off',0)); bp=B[0]>=.50 and B[1]>0
        print('B','PASS' if bp else 'FAIL',fmt(B),'bar >=0.50 and lower >0')
        C={k[2:]:v for k,v in D.items() if k.startswith('C.')}
        err=(C['H']-sum(C[s] for s in ['Q','K','Vmarker','Vrest'])).abs().max()
        check('C endpoints, Shapley efficiency, sham',max(err,C['err'].max(),C['shamV'].abs().max())<1e-10,
              f'corner={C["err"].max():.3e} efficiency={err:.3e} sham={C["shamV"].abs().max():.3e}')
        print('C vocab logratio: symmetric mean [interval]; recipients held at ~, ⏎ respectively. First Q,K,Vmarker,Vrest additive; other patch rows not additive.')
        for key,a in C.items():
            if key=='err': continue
            print(f'{key:13s} {est(a.mean(1))}  {a[:,0].mean():+.5f} {a[:,1].mean():+.5f}  /H={a.mean()/C["H"].mean():+.5f}')
        h=ci(C['H'].mean(1)); v=ci((C['Vmarker']-.5*C['H']).mean(1))
        cp=h[0]>=.50 and h[1]>0 and v[1]>0
        print('C','PASS' if cp else 'FAIL','H=',fmt(h),'Vmarker−0.50H=',fmt(v),'bars H>=0.50 and positive CIs')
    return bp,cp

def genstats(J):
    x=J[:,:-1]; y=J[:,1:]; dot=x==DOT; nl=y==NL; tilde=y==TI; ng=(dot&nl).sum(1); tg=(dot&tilde).sum(1)
    def distinct(i): return len(t.unique(i))/len(i)
    return {'any。⏎':(ng>0).double(),'count。⏎':ng.double(),'opp。':dot.sum(1).double(),
            'count。~':tg.double(),'⏎':(J==NL).sum(1).double(),'~':(J==TI).sum(1).double(),
            'distinctBG':t.tensor([distinct(z) for z in x*384+y]),
            '愛你':((x==m.id['愛'])&(y==m.id['你'])).sum(1).double(),
            'adjacentRepeat':(x==y).sum(1).double()}

def reportgen(name,s):
    print(name,' '.join(f'{k}={v.mean():.5f}' for k,v in s.items()),
          f'⏎|。={s["count。⏎"].sum()/s["opp。"].sum():.5f} ~|。={s["count。~"].sum()/s["opp。"].sum():.5f} any_n={int(s["any。⏎"].sum())}')

def test_D(corpus):
    tick('D | one injected separator; equal RNG on each of four paths; risk in continuation, no primer counted')
    num=1536; start=[STEMS[i%len(STEMS)].split('。')[0]+'。' for i in range(num)]
    print(f'n={num} first seed={PRIME0} n_draw=64 masks=1 temp=0.85; stem count={len(STEMS)} per_stem={num//len(STEMS)}')
    print('The D44 stems already have one bare ⏎ before the first 。. This is a 。⏎ vs 。~ manipulation, not ⏎ vs never having seen one.')
    D={}
    for off in (False,True):
        for sign in ('~','\n'):
            pre=[s+sign for s in start]; J=batch(PRIME0,num,64,off,pre)
            check(f'prompt {off} {nice(sign)}',t.equal(ids(pre),J[:,:-64]) and not (J==1).any())
            s=genstats(J[:,-64:]); D[off,sign]=s
            reportgen(('off ' if off else 'stock ')+nice(sign),s)
    def lift(off,key): return D[off,'\n'][key]-D[off,'~'][key]
    for key in D[False,'~']:
        a=lift(False,key); b=lift(True,key)
        print(f'D {key} ⏎ minus ~: stock={est(a)} off={est(b)} stock-minus-off={est(a-b)}')
    a=lift(False,'any。⏎'); b=lift(True,'any。⏎'); c=ci(a); d=ci(a-b)
    fract=d[0]/c[0] if c[0] else float('nan')
    ok=c[0]>=.08 and c[1]>0 and fract>=1/3 and d[1]>0
    print('D','PASS' if ok else 'FAIL',f'fraction removed={fract:.5f} risk lift bar >=0.08; removal >=1/3; positive lift and change CIs')
    for i,stem in enumerate(start[:len(STEMS)]):
        print('D stem',nice(stem),f'Δstock={a[i::12].mean():+.5f} Δoff={b[i::12].mean():+.5f} difference={(a-b)[i::12].mean():+.5f}')
    tick('Bare free writing, first 1024 fresh pairs. Count on the 80 draws (79 within-draw bigrams)')
    off=batch(GEN0,1024,80,True)
    s,z=[genstats(x[:,1:]) for x in (corpus[:1024],off)]
    reportgen('bare stock',s); reportgen('bare off',z)
    for key in s: print('bare',key,'off-stock',est(z[key]-s[key]))
    return ok

def spectrum(x,name,gram=False):
    s=(t.linalg.eigvalsh(x).flip(0).clamp_min(0) if gram else t.linalg.svdvals(x).square())
    p=s/s.sum(); print(name,f'PR={1/(p@p):.4f} top1={p[0]:.4f} top5={p[:5].sum():.4f} top10={p[:10].sum():.4f} K90={int((p.cumsum(0)<.9).sum())+1}')

def atlas(corpus,axis):
    tick('Natural atlas | t=0..79. Δ is stock minus alternate, no conditioning on the draw unless stated')
    I=corpus[:,:80]; time=t.arange(80); lag=time[:,None]-time[None]; past=lag>0
    pos=W['position.1'][:80,:80].masked_fill(lag<0,-t.inf).softmax(1)
    U=norm(m.embed); OV=W[H+'.o']@W[H+'.v']; qk=W[H+'.q'].T@W[H+'.k']
    q0=U @ W[H+'.q'].T; k0=U @ W[H+'.k'].T; v0=U @ OV.T; ovlens=v0 @ m.unembed.T
    print('Weight and centered-activation spectra (energy PR, top energy shares, 90% count)')
    for c in ['q','k','v','o']: spectrum(W[H+'.'+c],c)
    spectrum(qk,'QK'); spectrum(OV,'OV'); spectrum(ovlens,'noncontextual OV lens')
    # Estimate the constant on the first half; show held-out ablations on the second.
    mean=sum(trace(B).h.out.sum((0,1)) for B in I[:1024].split(32))/(1024*80)
    fs=defaultdict(list); sums=defaultdict(lambda:t.zeros(128)); grams=defaultdict(lambda:t.zeros(128,128))
    group=lambda:t.zeros(384,384)
    delta=group(); dvo=group(); mass=group(); baseline=group(); rec=group(); val=group(); neu=t.zeros(384,128)
    qsum=t.zeros(384,128); ksum=t.zeros_like(qsum); vsum=t.zeros_like(qsum)
    tmask=lookup(IMAGES); pmask=lookup(PERSONS)
    slots=lookup('~\n'); sign=lookup('~。\n？！')
    for pages in corpus.split(32):
        X=pages[:,:80]; Y=pages[:,1:]; d=trace(X); h=d.h; a=h.a; u=h.out
        s=finish(d); off=finish(d,0.)
        vout=h.v @ W[H+'.o'].T
        row=X.flatten()
        for tag,arr in [('q',h.q),('k',h.k),('valueOV',vout),('write',u),('inputL1',norm(d.r))]:
            flat=arr.flatten(0,1); sums[tag]+=flat.sum(0); grams[tag]+=flat.T@flat
        def acc(M,x): M.index_add_(0,row,x.flatten(0,1))
        acc(qsum,h.q); acc(ksum,h.k); acc(vsum,vout)
        acc(delta,s.p-off.p); acc(dvo,s.v-off.v); acc(neu,s.act-off.act)
        acc(val,vout @ m.unembed.T)
        tok=fn.one_hot(X,384).double()
        acc(mass,(a*past)@tok); acc(baseline,(pos*past)@tok); acc(rec,(a*past)@fn.pad(tok[:,:-1],(0,0,1,0)))
        D={}
        def add(label,z): D[label]=z.double().clone()
        def at(mask): return (a*mask).sum(-1)
        for name,mask in [('self',lag==0),('back1',lag==1),('back2to5',(lag>=2)&(lag<=5)),('back6to15',(lag>=6)&(lag<=15)),('back16+',lag>=16),('same',past&(X[:,:,None]==X[:,None,:])),
                          ('induct',past&(X[:,:,None]==fn.pad(X[:,:-1],(1,0),value=-1)[:,None,:])),
                          ('past~',past&(X[:,None,:]==TI)),('pastNL',past&(X[:,None,:]==NL)),('pastDOT',past&(X[:,None,:]==DOT)),
                          ('pastWord',past&WORD[X][:,None,:]),('pastMarker',past&slots[X][:,None,:]),
                          ('pastPostDOT',past&(fn.pad(X[:,:-1],(1,0),value=-1)[:,None,:]==DOT)),
                          ('pastPostMarker',past&slots[X.roll(1,1)][:,None,:]&(time>0)),
                          ('pastPerson',past&pmask[X][:,None,:]),('pastImage',past&tmask[X][:,None,:])]:
            add(name,at(mask)); zz=(pos*mask).sum(-1); add('pos_'+name,zz.expand_as(X))
        add('lag',at(lag)); add('peak',a.amax(-1)); add('entropy',-(a*a.clamp_min(1e-120).log()).sum(-1))
        add('qnorm',h.q.norm(dim=-1)); add('wnorm',u.norm(dim=-1)); add('resnorm',d.r.norm(dim=-1))
        add('qaxis',h.q @ (axis/axis.norm())); add('qaxisKey',h.k @ axis/math.sqrt(128))
        add('rawKeyPrevious',h.kr[:,:,:64] @ axis[:64]/math.sqrt(128)); add('rawKeyCurrent',h.kr[:,:,64:] @ axis[64:]/math.sqrt(128))
        add('TV',tv(s.p,off.p)); add('KL',kl(s.p,off.p)); add('vTV',tv(s.v,off.v)); add('vKL',kl(s.v,off.v))
        add('argmaxChange',s.p.argmax(-1)!=off.p.argmax(-1)); add('copy',s.g); add('dCopy',s.g-off.g)
        add('dNLL',((s.p.log()-off.p.log()).gather(-1,Y[...,None])).squeeze(-1))
        add('dFvoc',gap(s.z)-gap(off.z)); add('dFmix',lod(s.p)-lod(off.p))
        add('dF_direct_raw',u@(m.unembed[NL]-m.unembed[TI])); add('dF_MLP_raw',(s.mu-off.mu)@(m.unembed[NL]-m.unembed[TI]))
        for tag,idx in [('NL',NL),('~',TI),('DOT',DOT)]:
            add('P'+tag,s.p[:,:,idx]); add('dP'+tag,(s.p-off.p)[:,:,idx]); add('dV'+tag,(s.v-off.v)[:,:,idx])
            add('dCopy'+tag,((s.ptr-off.ptr)*(X[:,None,:]==idx)).sum(-1))
        for tag,mask in [('img',tmask),('person',pmask),('sign',sign)]:
            add('dP'+tag,(s.p-off.p)[:,:,mask].sum(-1)); add('dV'+tag,(s.v-off.v)[:,:,mask].sum(-1))
        # Direct-path intervention: restore MLP output everywhere; final norm still reacts.
        frozen=finish(d,0.,fixed=s.mu)
        add('fixedMLP_TV',tv(s.p,frozen.p)); add('fixedMLP_Fvoc',gap(s.z)-gap(frozen.z)); del frozen
        def route(name,att):
            replace=att @ vout
            y=finish(d,replace); add(name+'_attTV',tv(a,att)); add(name+'_TV',tv(s.p,y.p)); add(name+'_dPNL',s.p[:,:,NL]-y.p[:,:,NL]); add(name+'_dFvoc',gap(s.z)-gap(y.z))
        route('posOnly',pos.expand_as(a)); route('noPrev',score(h.q[:,:,64:],h.k[:,:,64:],1).softmax(2))
        route('noCurr',score(h.q[:,:,:64],h.k[:,:,:64],1).softmax(2))
        mark=past&slots[X][:,None,:]; cut=a.masked_fill(mark,0.); cut=cut/cut.sum(2,keepdim=True)
        route('cutMarkers',cut)
        y=finish(d,mean); add('mean_TV',tv(s.p,y.p)); add('mean_dFvoc',gap(s.z)-gap(y.z)); add('mean_dPNL',s.p[:,:,NL]-y.p[:,:,NL])
        for name,arr in D.items(): fs[name].append(arr)
    M={k:t.cat(v) for k,v in fs.items()}; del fs
    for k,gram in grams.items(): spectrum(gram-t.outer(sums[k],sums[k])/I.numel(),k,True)
    count=t.bincount(I.flatten(),minlength=384); denom=count.clamp_min(1).double()[:,None]
    for a in [qsum,ksum,vsum,mass,baseline,delta,dvo,rec,neu,val]: a/=denom
    print(f'n={I.numel()} unique={int((count>0).sum())} rare(n<30)={int((count<30).sum())} mean_write_norm={mean.norm():.6f} (estimated first 1024)')
    print('Noncontextual OV lens only: norm(embed)→V→O→unembed, not logits of a forward pass; mean contextual OV shown separately in atlas.tsv')
    print('axis Δq score changes by source char: unshifted previous-half (affects next key) | current-half | contextual shifted key; direct lens top and bottom')
    for c in '~。\n？！我你愛月的':
        i=m.id[c]; s0=k0[i]*axis/math.sqrt(128)
        print(ch(i),f'{sum(s0[:64]):+.5f} {sum(s0[64:]):+.5f} {ksum[i]@axis/math.sqrt(128):+.5f}',top(ovlens[i],4))
    print('contextual key shift means (unshifted previous and current halves); n>=100')
    for lab in ['rawKeyPrevious','rawKeyCurrent','qaxisKey','qaxis']:
        g=t.zeros(384).index_add_(0,I.flatten(),M[lab].flatten())/denom[:,0]; use=(count>=100).nonzero().flatten()
        ix=use[g[use].argsort()]; print(lab,' '.join(f'{ch(i)}:{g[i]:+.5f}' for i in t.cat((ix[:6],ix[-6:]))))
    check('attention bins',float((sum(M[k] for k in ('self','back1','back2to5','back6to15','back16+'))-1).abs().max())<1e-10)
    check('per-query probability conservation',float(delta.sum(1).abs().max())<1e-10)
    # History cuts at the query, never using Y. Format means latest ~ or newline immediately following 。.
    dot=I==DOT; mark=slots[I]; punct=sign[I]; word=WORD[I]; tag=mark & (I.roll(1,1)==DOT) & (time>0)
    prev=t.where(tag,time,-1).cummax(1).values
    prior=(prev>=0); priorNL=(I.gather(1,prev.clamp_min(0))==NL)&prior
    lastTI=t.where(I==TI,time,-1).cummax(1).values; dist=time-lastTI
    groups={'all':I>=0,'heldOut':(t.arange(N)[:,None]>=1024).expand_as(I),'prompt':time.expand_as(I)==0,
            '~internal':(I==TI)&(time>0),'。':dot,'⏎':I==NL,'？！':(I==m.id['？'])|(I==m.id['！']),
            'word':word,'wordAfter~':word&(I.roll(1,1)==TI),'wordAfter。':word&(I.roll(1,1)==DOT),'wordAfterNL':word&(I.roll(1,1)==NL),
            '。noPriorFormat':dot&~prior,'。latest。~':dot&prior&~priorNL,'。latest。⏎':dot&priorNL,
            '。noNL':dot&((I==NL).cumsum(1)==0),'。anyNL':dot&((I==NL).cumsum(1)>0),
            '。youngLater':dot&(lastTI>0)&(dist>=2)&(dist<=6),'。old':dot&(dist>=7),
            '。early':dot&(time<24),'。late':dot&(time>=56),'。late~':dot&prior&~priorNL&(time>=56),'。lateNL':dot&priorNL&(time>=56),
            'person':pmask[I],'image':tmask[I],'愛':I==m.id['愛'],'我':I==m.id['我'],'你':I==m.id['你']}
    cols=['self','back1','back2to5','back6to15','back16+','lag','peak','entropy','pos_self','pos_back1','pos_back16+']
    lists=[cols, ['past~','pastNL','pastDOT','pastWord','pastMarker','pos_pastMarker','pastPostDOT','pos_pastPostDOT','same','pos_same','induct','pos_induct'],
           ['qnorm','qaxis','wnorm','resnorm','TV','vTV','KL','vKL','dNLL','copy','dCopy','argmaxChange'],
           ['PNL','dPNL','dVNL','dCopyNL','P~','dP~','dV~','dCopy~','dPDOT','dPimg','dPperson','dPsign'],
           ['dFvoc','dFmix','fixedMLP_Fvoc','mean_dFvoc','cutMarkers_dFvoc','noPrev_dFvoc','noCurr_dFvoc','posOnly_dFvoc'],
           ['TV','fixedMLP_TV','mean_TV','cutMarkers_TV','noPrev_TV','noCurr_TV','posOnly_TV','cutMarkers_attTV','noPrev_attTV','noCurr_attTV','posOnly_attTV']]
    print('PriorFormat = latest 。~ or 。⏎ only; heldOut is second half for constant control. earlier excludes self. induct: earlier j with token at j−1 = query. dNLL = off NLL minus stock NLL.')
    for fields in lists:
        print('group n',' '.join(fields))
        for lab,mask in groups.items():
            if mask.any(): print(lab,int(mask.sum()),' '.join(f'{M[k][mask].mean():.5f}' for k in fields))
    for lab in ('all','。','。latest。~','。latest。⏎','~internal','word'):
        mask=groups[lab]; print('paired',lab,' '.join(k+'='+est((M[k]*mask).sum(1),mask.sum(1)) for k in ('dPNL','dP~','dFvoc','dCopy','TV','dNLL')))
    print('Average next-char changes stock minus off in probability units; no stratification by emitted token')
    for c in ['all','word','~','。','\n','我','你','愛','月','的']:
        n=count if c=='all' else count*lookup(c) if len(c)==1 else count*WORD
        d=n.double()/n.sum(); print(nice(c),'P',top(d@delta),'\n ',nice(c),'V',top(d@dvo),'\n ',nice(c),'prior keys by excess',top(d@(mass-baseline)))
        z=d@neu; ii=z.abs().topk(6).indices; print('  largest L1 MLP activation changes',' '.join(f'n{i}:{z[i]:+.5f}' for i in ii))
    mat=t.stack(list(M.values()),-1).reshape(-1,len(M)); table=t.zeros(384,len(M)).index_add_(0,I.flatten(),mat)/denom
    print('Rank of effects on frequent queries (n>=100), vs class counts')
    for lab in ['TV','KL','dCopy','dFvoc','dPNL','dP~','dPimg','dPperson','same','induct']:
        z=table[:,list(M).index(lab)]; available=(count>=100).nonzero().flatten(); rank=available[z[available].abs().argsort(descending=True)[:8]]
        print(lab,' '.join(f'{ch(i)}({int(count[i])}):{z[i]:+.5f}' for i in rank))
    with open('atlas.tsv','w',encoding='utf8') as fp:
        wr=csv.writer(fp,delimiter='\t',lineterminator='\n'); wr.writerow(['id','char','n','staticOV+/-','contextOV+/-','pastAttention+/-','pastMinusPos+/-','predecessorOfPast+/-','mixedDelta+/-','vocabDelta+/-']+list(M))
        for i in range(384):
            rest=[top(z[i]) for z in (val,mass,mass-baseline,rec,delta,dvo)]+[f'{z:.8g}' for z in table[i]]
            wr.writerow([i,ch(i),int(count[i]),top(ovlens[i])]+(rest if count[i] else ['NA']*len(rest)))
    # Full matrices should stay easy to use without a tensor library. Static lens rows for all, natural rows where observed.
    with open('edges.tsv','w',encoding='utf8') as fp:
        wr=csv.writer(fp,delimiter='\t',lineterminator='\n'); wr.writerow(['query_or_source','n','target','staticOV','contextOV','pastMass','posMass','pastPredecessorMass','dP','dV'])
        mats=t.stack([val,mass,baseline,rec,delta,dvo],-1).tolist(); static=ovlens.tolist()
        for i,c in enumerate(m.vocab):
            n=int(count[i]); name=ch(i)
            for j,dst in enumerate(m.vocab):
                wr.writerow([name,n,nice(dst),f'{static[i][j]:.8g}']+([f'{z:.8g}' for z in mats[i][j]] if n else ['NA']*6))
    for p,n in [('atlas.tsv',384),('edges.tsv',384*384)]:
        with open(p) as fp: sz=sum(1 for _ in fp)-1
        check(p,sz==n,f'{sz} rows sha256 {sha(p)}')

def main():
    global m,W,NL,TI,DOT,WORD
    tick('D75 | L1H1 head atlas | cross-references D44 D47')
    before=audit('start'); print('script sha256',sha('analyze.py'))
    m=load(threads=1); W=m.W
    NL,TI,DOT=m.encode('\n~。'); WORD=~lookup('~。\n？！ ，＊')
    print('CPU',m.embed.device,'precision',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
    print('config',m.c,'images',IMAGES,'person',PERSONS)
    check('CPU, one thread, vocab and D47 set',m.embed.device.type=='cpu' and t.get_num_threads()==1 and len(m.vocab)==384 and int(lookup(IMAGES).sum())==51)
    print(f'paired percentile CI=95% independent poems/frames/seed clusters R={R} deterministic bootstrap seed=7501225')
    ref=anchor()
    tick('Generate bare stock')
    corpus=batch(GEN0,N)
    check('fresh stock pages',corpus.shape==(2048,81) and not (corpus==1).any() and bool((corpus[:,0]==TI).all()),f'~ + 80 temp=0.85 n={N} seeds={GEN0}..{GEN0+N-1}')
    check('fresh endpoint vs stock generate',m.decode(corpus[-1].tolist())==poem(m,GEN0+N-1))
    a,axis=test_A(corpus,ref)
    b,c=test_BC(corpus)
    d=test_D(corpus)
    tick('Preregistered tests')
    n=sum([a,b,c,d]); verdict='SUPPORTED' if n==4 else 'PARTIALLY SUPPORTED' if n else 'REFUTED'
    print(f'D75 verdict={verdict} {n}/4 A={a} B={b} C={c} D={d}',flush=True)
    atlas(corpus,axis)
    txt=poem(m,20261225); Path('poem.txt').write_text(txt,encoding='utf8')
    print('Ritual poem stock seed 20261225, exact text in poem.txt; ⏎ = line break:',nice(txt))
    check('hashes unchanged',audit('end')==before)
    tick(f'D75 COMPLETE: {len(checks)} gates PASS; {verdict} {n}/4')

if __name__=='__main__':
    import contextlib
    with open('output.txt','w',encoding='utf8',buffering=1) as f,contextlib.redirect_stdout(f): main()
