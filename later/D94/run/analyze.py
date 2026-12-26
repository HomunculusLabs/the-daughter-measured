"""D94. From this run directory: dispatcher/dpy analyze.py
Only local text artifacts. No backpropagation, saved model or saved dictionary.
"""
import sys, os, gzip, json, hashlib, math, itertools, time
from pathlib import Path
from dataclasses import dataclass
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
os.environ['TMPDIR'] = str(HERE)
sys.path.insert(0, str(HERE.parents[1]))
OUT = open('output.txt', 'w', encoding='utf8', buffering=1)
START = time.monotonic()

def say(*parts, quiet=False):
    print(*parts, file=OUT)
    if not quiet:
        print(*parts, flush=True)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def stamp(s):
    say(f'[{time.monotonic()-START:.1f}s] {s}')

try:
    import torch as t
    import torch.nn.functional as F
    from tools.common import load, WDIR
    from daughter import rms_norm
except Exception as exc:
    say('blocked:', repr(exc)); raise

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_grad_enabled(False)
F64 = t.float64
P = 640
L = 80
V = 384
W = 128
M = 256
K = 6
N = P * L
BOOT = 1000
NPERM = 199
FIRST = 70000001
WEIGHTS = Path(WDIR)/'model.safetensors'
WSHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CORPUS = HERE.parent/'20261225-xmas-D70'/'main-stock.jsonl.gz'
CSHA = '6d5a47100ab8ab8eb1dfcf82f754bfdfc36c7d53b42b79949b39ba864a65e700'
PSHA = '6c1aee93390bda82f27943d1f7fb5aa6e1a8a1ff99f3b68af231bcd56d689970'
PROBES = ['prev~','prev⏎','prev。','prev我','prev你','prev愛','prevTag5','seenBefore','immediateRepeat','pos>40']

def gen(s): return t.Generator(device='cpu').manual_seed(s)
def ids(n=V): return t.arange(n)
def unit(a): return F.normalize(a, dim=1)
def safe(a,b): return t.where(b > 1.e-12, a / b.clamp_min(1.e-12), 0.)
def sym(i): return m.vocab[int(i)].replace('\n','⏎').replace('\t','⇥')
def neuron(i): return f'L{int(i)//W}n{int(i)%W}'
def members(i): return ''.join(sym(c) for c in t.where(TAGS[:,int(i)]>0)[0])
def vfmt(x): return f'{float(x):.5f}'
def ci(a):
    q = t.quantile(a.double(),t.tensor([.025,.975],dtype=F64))
    return f'[{q[0]:.5f}, {q[1]:.5f}]', float(q[0])
def norms(a): return a.square().sum(0).sqrt()
def normcols(a): return a/norms(a).clamp_min(1.e-10)
def centered(a):
    d = a.double()
    return normcols(d-d.mean(0))
def group_sum(a, c):
    return t.zeros(V,a.shape[1],dtype=a.dtype).index_add_(0,c,a)
def group_means(a,c):
    return group_sum(a,c)/c.bincount(minlength=V).clamp_min(1)[:,None]
def within(a,c):
    d=a.double()
    return d-group_means(d,c)[c]

def logp(x, rows):
    # Same as stock, except x is supplied at the OUTPUT of the last RMS norm.
    n=rows.size(1)
    logits=x@m.unembed.T + m.W['bias'][:n]
    both=t.cat((logits,m._scores(x,'pointer',m.c['heads'])),-1).softmax(-1)
    p,copy=both.split((V,n),dim=-1)
    return (p+t.zeros_like(p).scatter_add_(2,rows[:,None,:].expand(-1,n,-1),copy)).log()

def extract(rows):
    x=m.embed[rows]
    acts=[]
    for j in range(2):
        h,add=rms_norm(x),0
        for i in range(2):
            k=f'layers.{j}.heads.{i}'
            att=m._scores(h,k,i).softmax(-1)
            add=add+att@(h@m.W[k+'.v'].T)@m.W[k+'.o'].T
        x=x+add
        a=(rms_norm(x)@m.W[f'layers.{j}.first'].T).relu()
        acts.append(a)
        x=x+a@m.W[f'layers.{j}.second'].T
    return rms_norm(x),t.cat(acts,-1)

def pages():
    say('D70 main-stock.jsonl.gz sha256',sha(CORPUS))
    assert sha(CORPUS)==CSHA
    rows=[]; seen=set(); group=set()
    with gzip.open(CORPUS,'rt',encoding='utf8') as f:
        for i in range(3*P):
            rec=json.loads(next(f))
            assert rec['label']=='stock (original weights)' and rec['pointer']=='on' and rec['seed']==FIRST+i
            text=rec['text']
            assert len(text)==81 and text[0]=='~' and text not in seen
            group.add(text)
            row=[m.id[c] for c in text]
            assert 1 not in row
            if i%P in {0,P-1}:
                assert text==m.generate('~',80,temperature=0.85,seed=FIRST+i)
            rows.append(row)
            if (i+1)%P==0:
                say(f"{'ABT'[i//P]} seeds {FIRST+i-P+1}..{FIRST+i}, poems={P}, distinct={len(group)}, states={N}, characterTypes={len(set(itertools.chain.from_iterable(q[1:] for q in rows[-P:])))}")
                seen.update(group);group.clear()
    say(f'Corpus PASS stock regenerations=6/6 splitDuplicatePoems=0 poems={len(rows)} positions={L} histories=1..80 states={len(rows)*L} temperature=0.85 prompt=~')
    return t.tensor(rows)

def forward_gates(rows):
    z=rows[::P]
    cache={}
    stock=m.forward(z,cache)
    x,a=extract(z)
    gap=float((stock-logp(x,z)).abs().max())
    agap=float((a-t.cat([cache[f'layers.{l}.mlp'] for l in (0,1)],-1)).abs().max())
    wrong=float((stock-logp(x.roll(1,-1),z)).abs().max())
    pgap=max(float((extract(z[:,:i])[0][:,-1]-x[:,i-1]).abs().max()) for i in [1,2,17,40,70,80])
    say(f'Forward check vs stock max|ΔlogP|={gap:.3e} max|ΔReLU|={agap:.3e} prefix gap={pgap:.3e} rolled-state error={wrong:.3f}')
    assert max(gap,agap,pgap)<1e-8 and wrong>0.1
    assert set(members(2))==set('自吾我') and set(members(3))==set('汝你君妳')
    say('Tag anchors >0.3 row2='+members(2)+' row3='+members(3)+' row5='+members(5)+' rows=0..95 PASS')

@dataclass
class Block:
    rows:t.Tensor
    x:t.Tensor
    a:t.Tensor
    c:t.Tensor
    h:t.Tensor
    prompt:t.Tensor

def block(rows):
    # Preallocate; don't keep full-vocabulary readouts. Rows include prompt at 0.
    x=t.empty(N,W); a=t.empty(N,M)
    for j,r in enumerate(rows.split(16)):
        y,ac=extract(r)
        sl=slice(j*16*L,(j+1)*16*L)
        x[sl]=y[:,1:].reshape(-1,W)
        a[sl]=ac[:,1:].reshape(-1,M)
        if j==0: prompt=y[0,0].clone()
    c=rows[:,1:].reshape(-1)
    prev=rows[:,:-1].reshape(-1)
    seen=((rows[:,1:,None]==rows[:,None,:-1]).tril()).any(-1).flatten()
    h=t.stack([prev==m.id[k] for k in ['~','\n','。','我','你','愛']]+[TAGS[prev,5].bool(),seen,prev==c,(t.arange(1,L+1)>40).repeat(P)],1).float()
    assert not seen[0] or c[0]==m.id['~']
    assert (h[:,7]>=h[:,8]).all()
    return Block(rows,x,a,c,h,prompt)

# Nonnegative matching pursuit. q stores correlations of the residual with all
# directions. Each selected direction is masked out, even if later set to 0.
def encode(x,d,k=K):
    assert k<=len(d) and t.isfinite(d).all() and float((d.norm(dim=1)-1).abs().max())<2e-5
    gram=d@d.T
    out=t.zeros(len(x),len(d),dtype=x.dtype)
    for b,u in enumerate(x.split(1024)):
        p=u@d.T; q=p.clone()
        index=t.empty(len(u),k,dtype=t.long)
        w=t.empty(len(u),k,dtype=x.dtype)
        for j in range(k):
            v,i=q.max(1)
            v.clamp_min_(0)
            index[:,j]=i; w[:,j]=v
            if j+1<k:
                q.addcmul_(v[:,None],gram.index_select(0,i),value=-1.)
                q.scatter_(1,i[:,None],-t.inf)
        if k>1:
            g=gram[index[:,:,None],index[:,None,:]]
            r=p.gather(1,index)
            for _ in range(2):
                for j in range(k):
                    w[:,j].add_((r[:,j]-(w*g[:,j]).sum(1))/g[:,j,j]).clamp_min_(0.)
        out[b*1024:(b+1)*1024].scatter_(1,index,w)
    assert t.isfinite(out).all() and out.min()>=0 and (out>0).sum(1).max()<=k
    return out

def code_gate():
    rng=gen(9400)
    u=t.zeros(2157,W)
    ix=t.rand(len(u),W,generator=rng).topk(K,1).indices
    u.scatter_(1,ix,t.rand(len(u),K,generator=rng)+.2)
    e=t.eye(W)
    diff=(encode(u,e)-u).abs().max()
    wrong=encode(u,-e).abs().max()
    assert diff<1.e-6 and wrong==0
    # Nonorthogonal, independently scalar-coded cases including final short chunk.
    d=unit(t.randn(M,W,generator=rng,dtype=F64))
    xx=t.randn(9,W,generator=rng,dtype=F64)
    zz=encode(xx,d)
    for x,z in zip(xx,zz):
        ref=t.zeros_like(z); support=[]
        for _ in range(K):
            corr=d@(x-ref@d); corr[support]=-t.inf
            j=int(corr.argmax()); support.append(j); ref[j]=max(0.,float(corr[j]))
        for _ in range(2):
            for j in support: ref[j]=max(0.,float(ref[j]+d[j]@(x-ref@d)))
        assert (z-ref).abs().max()<1e-10
    say(f'Coder PASS orthogonal fixed-support mixtures max error={diff:.2e}, reversed dictionary max activity={wrong:.2e}, scalar pursuit=9/9')

def draw(x,seed):
    return unit(x[t.randperm(len(x),generator=gen(seed))[:M]])

def learn(bl,seed):
    mu=bl.x.double().mean(0).float(); x=bl.x-mu
    d=draw(x,seed); rng=gen(seed+10)
    denom=float(x.square().sum())
    for epoch in range(1,17):
        z=encode(x,d)
        cross=(z.T@x).double(); zz=(z.T@z).double()
        if epoch in (1,2,4,8,12,16):
            stamp(f'fit seed={seed} preUpdate={epoch} trainFVE={1-float((x-z@d).square().sum())/denom:.6f} used={int((zz.diag()>0).sum())}/{M}')
        # Exact fixed-code unit-row minimizer, sequential (Gauss-Seidel).
        dd=d.double()
        for i in range(M):
            u=cross[i]-zz[i]@dd+zz[i,i]*dd[i]
            if u.norm()<1.e-8:
                u=x[int(t.randint(len(x),(1,),generator=rng))].double()
            dd[i]=u/u.norm()
        d=dd.float()
    z=encode(x,d)
    say(f'fit seed={seed} after=16 trainFVE={1-float((x-z@d).square().sum())/denom:.6f} used={int((z.sum(0)>0).sum())}/{M}')
    return mu,d,z

def kl(b,recon):
    # All keys, queries and logits recomputed; prompts themselves identical.
    total=0.
    for j,r in enumerate(b.rows.split(16)):
        v=recon[j*16*L:(j+1)*16*L].reshape(-1,L,W).double()
        y=t.cat((b.prompt.view(1,1,-1).expand(len(r),1,-1),v),1)
        stock=m.forward(r)[:,1:]
        sub=logp(y,r)[:,1:]
        total+=float(((stock-sub)*stock.exp()).sum())
    val=total/len(recon)
    assert math.isfinite(val) and val>-1e-8
    return val

def bootstrap():
    v=t.randint(P,(BOOT,P),generator=gen(9433))
    return t.zeros(BOOT,P,dtype=F64).scatter_add_(1,v,t.ones_like(v,dtype=F64))

@dataclass
class Result:
    score:float
    cond:float
    loss:t.Tensor
    kl:float|None

def reconstruction(A,B,T,ma,da,mb,db,zt,bt,rt,d0,boot):
    target=T.x.double()
    xt=T.x-ma; xa=A.x-ma
    den=(target-ma.double()).square().view(P,-1).sum(1)
    dem=boot@den
    wc=within(target,T.c); wden=wc.square().sum()
    say(f'Within-current-id share on test={float(wden/den.sum()):.5f} (squared distances, denominator A mean)')
    results={}
    def score(name,y,z=None,read=False):
        loss=(target-y.double()).square().view(P,-1).sum(1)
        fve=1-float(loss.sum()/den.sum())
        cond=1-float((wc-within(y,T.c)).square().sum()/wden)
        kld=kl(T,y) if read else None
        results[name]=Result(fve,cond,loss,kld)
        kltext='-' if kld is None else f'{kld:.6f}'
        count='-' if z is None else f'{float((z>0).float().sum(1).mean()):.4f}'
        used='-' if z is None else str(int((z.sum(0)>0).sum()))
        say(f'RECON {name:20s} FVE={fve:.5f} within={cond:.5f} KL={kltext} meanNonzero={count} used={used}')
    def ev(name,d,k=K,read=False,z=None):
        if z is None: z=encode(xt,d,k)
        score(name,ma+z@d,z,read)
    say('RECON: all test states, mean A denominator. KL=mean nats/position stock||reconstructed raw mixture. k=6 unless stated.')
    ev('learned-A',da,read=True,z=zt)
    score('learned-B',mb+bt@db,bt)
    freq=A.c.bincount(minlength=V)
    char=group_means(A.x.double(),A.c).float(); char[freq==0]=ma
    pred=char[T.c]
    score('currentId',pred,read=True)
    assert abs(results['currentId'].cond)<1.e-8
    am=A.a.double().mean(0); aa=A.a.double()-am
    coef=t.linalg.pinv(aa.T@aa,hermitian=True)@(aa.T@xa.double())
    score('dense-AllReLU',ma+(T.a.double()-am)@coef,read=True)
    eigen,Q=t.linalg.eigh(xa.double().T@xa.double()/len(xa))
    pc=Q.flip(1).T.float().contiguous(); pca=t.cat([pc,-pc])
    zpc=encode(xt,pca)
    ref=(xt@pc.T).abs().topk(K,1).values.square().sum()
    err=abs(float((zpc@pca).square().sum()/ref)-1.)
    assert err<1.e-5
    say('Signed PCA selected energy relative discrepancy vs direct top-k',f'{err:.3e}')
    ev('signed-PCA',pca,read=True,z=zpc)
    write=unit(t.cat([m.W[f'layers.{l}.second'].T for l in range(2)]).float())
    axes=unit(m.W['input.meaning'].T.float())
    ev('ReLU-write',write,read=True)
    ev('signed-input-axes',t.cat([axes,-axes]),read=True)
    randoms=[]
    for i in range(8):
        name='state-'+str(i); randoms.append(name)
        d=d0 if i==0 else draw(xa,9450+i)
        ev(name,d,read=(i==0),z=rt if i==0 else None)
    for family in ['iso','cov']:
        for i in range(4):
            name=family+'-'+str(i);randoms.append(name)
            u=t.randn(M,W,dtype=F64,generator=gen((9470 if family=='iso' else 9480)+i))
            if family=='cov': u=(u*eigen.clamp_min(0).sqrt())@Q.T
            ev(name,unit(u.float()),read=i==0)
    for family in ('state','iso','cov'):
        vals=[results[n].score for n in randoms if n.startswith(family+'-')]
        say(f'Frozen {family} draws={len(vals)} range={min(vals):.5f}..{max(vals):.5f} mean={sum(vals)/len(vals):.5f}')
    for k in (1,3,12):
        for name,d in [('learned-A',da),('state-0',d0),('signed-PCA',pca)]: ev(f'{name}/k={k}',d,k)
    best=max(randoms,key=lambda n:results[n].score)
    a=results['learned-A']; b=results['learned-B']
    good=a.score>=.75
    say(f'R FVE A={a.score:.5f} CI95={ci(1-(boot@a.loss)/dem)[0]} B={b.score:.5f} A-B={a.score-b.score:+.5f} bestFrozen={best}')
    for name in [best,'signed-PCA','currentId','dense-AllReLU']:
        other=results[name]; gap=a.score-other.score
        interval,low=ci((boot@(other.loss-a.loss))/dem)
        if name in (best,'signed-PCA'): good &= gap>=.05 and low>0.
        say(f'R A minus {name} ΔFVE={gap:+.5f} CI95={interval} Δwithin={a.cond-other.cond:+.5f}')
    say('R', 'PASS' if good else 'FAIL', 'criteria: A>=0.75, gaps>=0.05 vs frozen and PCA, positive lower bounds')
    return good

# Evaluate tag correlations via sufficient statistics grouped by id. Makes it
# cheap to relabel WHOLE character types, rather than scrambling individual tokens.
def tagstat(x,c):
    return group_sum(centered(x),c),c.bincount(minlength=V).double()

def tcorr(stat,tab):
    sums,count=stat
    pos=count@tab
    return safe(tab.T@sums,(pos*(1-pos/count.sum())).clamp_min(0).sqrt()[:,None])

def paired_r(n,sx,sy,sxx,sxy):
    # y is binary.
    return safe(sxy-sx*sy/n,((sxx-sx*sx/n).clamp_min(0)*(sy-sy*sy/n).clamp_min(0)).sqrt())

def matched_boot(x,y,boot):
    def totals(v): return boot@v.view(P,L,-1).sum(1)
    return paired_r(N,totals(x),totals(y),totals(x*x),totals(x*y)).mean(1)

def tag_test(A,T,za,zt,ra,rt,boot):
    count=A.c.bincount(minlength=V)
    p=count.double()@TAGS
    types=(TAGS*(count[:,None]>=20)).sum(0)
    rows=t.where((p>=N*.005)&(N-p>=N*.005)&(types>=3))[0]
    assert len(rows)>0
    tab=TAGS[:,rows]; j=ids(len(rows))
    modal=(count[:,None]*tab).argmax(0)
    y=tab[T.c]; keep=(T.c[:,None]!=modal).double()
    n=keep.sum(0); pos=(keep*y).sum(0); valid=(pos>0)&(n>pos)
    say(f'T: eligible={len(rows)}/96 fitA >=0.5% on and off, >=3 positive types with >=20 tokens. mode-removed estimable={int(valid.sum())}.')
    stats={}; results={}; keys=['learned-A','ReLU','state-0']
    for name,tr,te in zip(keys,(za,A.a,ra),(zt,T.a,rt)):
        stats[name]=(tagstat(tr,A.c),tagstat(te,T.c))
        ta,tt=[tcorr(s,tab) for s in stats[name]]
        ix=ta.argmax(1); vals=tt[j,ix]; x=te[:,ix].double()
        direct=paired_r(N,x.sum(0),y.sum(0),x.square().sum(0),(x*y).sum(0))
        assert float((direct-vals).abs().max())<1e-7
        reps=matched_boot(x,y,boot)
        rest=paired_r(n,(x*keep).sum(0),pos,(x.square()*keep).sum(0),(x*y*keep).sum(0))
        results[name]=(ix,vals,reps,rest)
        say(f'T {name:11s} testMacroR={vals.mean():.5f} CI95={ci(reps)[0]} selectedTrain={ta[j,ix].mean():.5f} modeRemoved={rest[valid].mean():.5f} r>=0.6={int((vals>=.6).sum())}/{len(rows)}')
    iu,vu,bu,ru=results['learned-A']; good=True
    for name in keys[1:]:
        _,v,b,_=results[name]; interval,lo=ci(bu-b); gap=float((vu-v).mean())
        say(f'T A minus {name} Δr={gap:+.5f} CI95={interval} tagWins={int((vu>v).sum())}/{len(rows)}')
        good &= gap>=.05 and lo>0
    # Unseen ids are a bin unto themselves. Other bins [1],[2,3],[4,7],...
    bins=t.where(count>0,t.floor(t.log2(count.double().clamp_min(1))),-1)
    pools=[t.where(bins==j)[0] for j in bins.unique()]
    rng=gen(9490); null=[]
    for _ in range(NPERM):
        perm=ids()
        for pool in pools: perm[pool]=pool[t.randperm(len(pool),generator=rng)]
        assert (bins[perm]==bins).all()
        fake=tab[perm]; ta,tt=[tcorr(s,fake) for s in stats['learned-A']]
        null.append(float(tt[j,ta.argmax(1)].mean()))
    null=t.tensor(null,dtype=F64); q=float(t.quantile(null,.95)); good &= float(vu.mean())>q
    say(f'T frequency-bin type permutations={NPERM} nullMean={null.mean():.5f} null95={q:.5f} nullMax={null.max():.5f} >=observed={int((null>=vu.mean()).sum())}/{NPERM}')
    f=open('tags.tsv','w',encoding='utf8'); header='row\tmembers\tmodal\tfitCount\tatom\trAtom\tneuron\trNeuron\tfrozen\trFrozen\trMinusModal-A\trMinusModal-N\trMinusModal-F'
    print(header,file=f);say(header,quiet=True)
    for i in vu.argsort(descending=True).tolist():
        r=int(rows[i]); cols=[str(r),members(r),sym(modal[i]),str(int(p[r]))]
        for key in keys:
            ix,v,_,_=results[key]
            cols += [neuron(ix[i]) if key=='ReLU' else str(int(ix[i])),vfmt(v[i])]
        cols+=[vfmt(results[key][3][i]) if valid[i] else '-' for key in keys]
        line='\t'.join(cols);print(line,file=f);say('TAG '+line,quiet=True)
    f.close()
    say('T', 'PASS' if good else 'FAIL','criteria: macro gap >=0.05 vs ReLU and frozen, positive lower bounds, above shuffle 95th')
    return good

# History probes: all partial correlations after demeaning in each current-id stratum.
def histories(A,B,T,za,zt,zb,bt,ra,rt):
    labs=normcols(within(T.h,T.c)); selected={}; scores={}; features={}
    for name,split,tr,te in [('A',A,za,zt),('B',B,zb,bt),('ReLU',A,A.a,T.a),('state-0',A,ra,rt)]:
        train=normcols(within(split.h,split.c)).T@normcols(within(tr,split.c))
        ix=train.abs().argmax(1); orient=train[ids(len(PROBES)),ix].sign()
        sel=normcols(within(te[:,ix],T.c))*orient
        scores[name]=(sel*labs).sum(0)
        selected[name]=(ix,orient); features[name]=sel
        say(f'C {name:9s} meanOrientedR={scores[name].mean():.5f} r>=0.40={int((scores[name]>=.40).sum())}/{len(PROBES)}')
    # Shuffling a whole label row preserves joint labels, all id frequencies and
    # their means. perm[order] contains uniform permutations within each id.
    rng=gen(9491); order=T.c.argsort(); perm=t.empty_like(order); null=[]
    both=t.stack([features['A'],features['B']])
    for _ in range(NPERM):
        perm[order]=(T.c.double()+t.rand(N,generator=rng,dtype=F64)).argsort()
        assert (T.c[perm]==T.c).all()
        null.append(float((both*labs[perm]).sum(1).abs().max()))
    null=t.tensor(null,dtype=F64); cut=float(t.quantile(null,.95))
    ab=(features['A']*features['B']).sum(0)
    say(f'C within-id shuffles={NPERM} max-family |r| 95th={cut:.5f} largest={null.max():.5f}')
    def nameit(name,i):
        ix,sign=selected[name]; val=neuron(ix[i]) if name=='ReLU' else str(int(ix[i]))
        return ('+' if sign[i]>=0 else '-')+val
    wins=[]
    for i,label in enumerate(PROBES):
        r=min(float(scores['A'][i]),float(scores['B'][i])); ok=r>=.40 and r>cut and ab[i]>=.60
        if ok: wins.append(i)
        fields=' '.join(f'{name}={nameit(name,i)}:{scores[name][i]:.5f}' for name in scores)
        say(f'CONTEXT {label:16s} positives={int(T.h[:,i].sum())} {fields} AB={ab[i]:.5f} pass={bool(ok)}')
    def distinct(z):
        return all(len({int(selected[k][0][i]) for i in z})==len(z) for k in ('A','B'))
    subset=next(z for n in range(len(wins),-1,-1) for z in itertools.combinations(wins,n) if distinct(z))
    good=len(subset)>=2
    say('C', 'PASS' if good else 'FAIL',f'qualifiers={len(wins)} distinct={len(subset)}/{len(PROBES)}',','.join(PROBES[i] for i in subset) or '(none)')
    return {int(selected['A'][0][i]) for i in wins},good

def atlas(A,T,za,zt,ba,bt,high):
    # All queries go A->counterpart. Select on A alone, never choose by test r.
    fit= centered(za); test=centered(zt)
    picks=[]
    for name,x,y in [('neuron',A.a,T.a),('tag',TAGS[A.c],TAGS[T.c]),('secondFit',ba,bt)]:
        c=fit.T@centered(x); other=test.T@centered(y)
        ix=c.argmax(1); val=other[ids(M),ix]
        picks.append((ix,val))
        say(f'ATOM nearest-{name} test median={val.quantile(.5):.5f} mean={val.mean():.5f} r>=0.50={int((val>=.50).sum())}/{M} r>=0.70={int((val>=.70).sum())}/{M} uniqueTargets={ix.unique().numel()}')
    del fit,test
    nr,tr,br=[v for _,v in picks]
    say(f'ATOM test bestNeuron<0.50 and bestTag<0.50={int(((nr<.5)&(tr<.5)).sum())}/{M}; also B>=0.70={int(((nr<.5)&(tr<.5)&(br>=.70)).sum())}/{M}')
    f=open('features.tsv','w',encoding='utf8'); header='atom\ttestN\tactiveFraction\tneuron\trN\ttag\trTag\tB\trB\twithinShare\tcurrentTop100\tprevTop100\tthreeHighContexts'
    print(header,file=f);say(header,quiet=True)
    y=zt.T.contiguous()
    prev=T.rows[:,:-1].reshape(-1)
    within_share=safe(within(zt,T.c).square().sum(0),(zt.double()-zt.double().mean(0)).square().sum(0))
    def common(c):
        count=c.bincount(minlength=V); vals,ix=count.topk(4)
        return ','.join(f'{sym(j)}:{int(v)}' for j,v in zip(ix,vals) if v>0)
    def context(j):
        p,o=divmod(int(j),L); row=T.rows[p]; o+=1
        return ''.join(sym(c) for c in row[max(0,o-5):o])+f'【{sym(row[o])}】'
    for i,v in enumerate(y):
        count=int((v>0).sum()); index=v.topk(min(count,100)).indices
        cols=[str(i),str(count),vfmt(count/N)]
        for k,(ix,r) in enumerate(picks):
            cols += [neuron(ix[i]) if k==0 else str(int(ix[i])),vfmt(r[i])]
        cols += [vfmt(within_share[i]),common(T.c[index]),common(prev[index]),' | '.join(context(j) for j in index[:3])]
        line='\t'.join(cols);print(line,file=f);say('FEATURE '+line,quiet=i not in high)
    f.close()
    say(f'ATOM activity within-current-id share median={within_share.median():.5f} features.tsv rows={M}')

def main():
    global m,TAGS
    say('D94 — a dictionary of her own features. 2026-12-25 runner-astra CPU only. D07 D15 D70 inputs/conventions, no fork.')
    say('PREREG.md sha256',sha('PREREG.md'),'analyze.py sha256',sha(__file__))
    say('weights start sha256',sha(WEIGHTS))
    assert sha(WEIGHTS)==WSHA
    assert hashlib.sha256(Path('PREREG.md').read_bytes().split(b'\n## Addendum')[0]).hexdigest()==PSHA
    try: m=load(threads=1)
    except Exception as exc:
        say('blocked:',repr(exc)); raise
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu'
    assert (m.c['layers'],m.c['width'],m.c['vocab'])==(2,W,V)
    say(f'torch={t.__version__} threads={t.get_num_threads()} device={m.embed.device} nice={os.nice(0)} width={W} atoms={M} layers=2 neurons=256 descriptors=96 k={K} passes=16 testPoemBootstrap={BOOT} CI95=95%')
    TAGS=(m.W['descriptors'][:96].T>.3).double()
    code_gate(); rows=pages(); forward_gates(rows)
    A,B,T=[block(x) for x in rows.split(P)]
    stamp('PASS all input gates; fitting on A then independently B')
    ma,da,za=learn(A,9401);mb,db,zb=learn(B,9402)
    zt=encode(T.x-ma,da); bt=encode(T.x-mb,db)
    d0=draw(A.x-ma,9401); ra=encode(A.x-ma,d0); rt=encode(T.x-ma,d0)
    boot=bootstrap(); stamp('reconstruction')
    r=reconstruction(A,B,T,ma,da,mb,db,zt,bt,rt,d0,boot)
    stamp('tag matches')
    tt=tag_test(A,T,za,zt,ra,rt,boot)
    stamp('history matches')
    high,c=histories(A,B,T,za,zt,zb,bt,ra,rt)
    del ra,rt,zb,B
    stamp('full feature table')
    ba=encode(A.x-mb,db)
    atlas(A,T,za,zt,ba,bt,high)
    poem=m.generate('~',80,temperature=.85,seed=20261225)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    say('Ritual only seed=20261225, verbatim:',poem)
    say('sha256 tags.tsv',sha('tags.tsv'),'features.tsv',sha('features.tsv'))
    say('weights end sha256',sha(WEIGHTS))
    assert sha(WEIGHTS)==WSHA
    n=sum(map(int,(r,tt,c)))
    verdict='SUPPORTED' if n==3 else 'REFUTED' if n==0 else 'PARTIALLY SUPPORTED'
    stamp(f'VERDICT D94 {verdict} {n}/3 R={r} T={tt} C={c}; gates passed, weights unchanged')

if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        say('STOP: exception before completed verdict',traceback.format_exc())
        raise
    finally: OUT.close()
