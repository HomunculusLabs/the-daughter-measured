"""D145. From this directory: dispatcher/dpy analyze.py
Only the D95 M/E diagnostic affine translator is fit, in memory. No model training.
See PREREG.md. scores.pt holds test poems (IDs), grid input IDs and predictions.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import Counter
import hashlib
import gzip
import json
import math
import time
import traceback
from array import array
import torch

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, poem, WDIR
from daughter import Daughter, rms_norm
WEIGHTS = Path(WDIR) / 'model.safetensors'
CORPUS = HERE.parent / '20261224-wave6-D47/poems-fresh-on.jsonl.gz'
PIN = {WEIGHTS: '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
       CORPUS: 'f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295',
       HERE/'PREREG.md': 'e3a6f1885a68d0afc627da014856d0f93e95d37343baab3a5ef9e19cb7985b18'}
N, FIRST, T, TEMP = 1536, 271450001, 80, 0.85
FIT, VAL, B, D, VOC = 1536, 256, 32, 128, 384
LF, DOT, Q, BANG = 6, 2, 18, None
REAL = ['S','V','E']
READERS = REAL + ['S_eq','E_eq']
CELLS = ['RM','RU','IM','IU']
REPS, SEED = 2000, 145027
DT = torch.float64
EPS = 1e-9
CLOCK = time.monotonic()
WORST = Counter()

def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def out(*args):
    print(*args, file=log, flush=True)

def status(*args):
    out(*args)
    print(f'{time.monotonic()-CLOCK:.1f}s', *args, flush=True)

def gate(ok, *args):
    out('PASS' if ok else 'FAIL', *args)
    if not ok:
        raise ValueError(' '.join(map(str,args)))

def close(a,b,name):
    diff = float((a-b).abs().max())
    if not diff <= EPS:
        raise ValueError(f'{name} {diff:.4g}')
    WORST[name] = max(WORST[name], diff)

def masked(p):
    p = p.clone()
    p[..., 1] = 0
    return p / p.sum(dim=-1, keepdim=True)

# D95's M/E calibration (Adam steps and loss order as in D95, no model grads).
class FitReader:
    def __init__(self, m):
        self.W = {k:m.W[k].float() for k in ['bias','pointer.q','pointer.k','position.2']}
        self.c = m.c
        self.U = m.unembed.T.float()
        self.keep = (torch.arange(VOC)!=1).float()
    def read(self, h, ids, A):
        x = rms_norm(h + (h @ A[:-1] + A[-1]))
        logits = x @ self.U + self.W['bias'][:ids.shape[1]]
        scores = Daughter._scores(self,x,'pointer',2)
        both = torch.cat([logits,scores],-1).softmax(-1)
        p = both[:,:,:VOC].scatter_add(2,ids[:,None,:].expand(-1,ids.shape[1],-1),both[:,:,VOC:])
        p = p * self.keep
        return p/p.sum(-1, keepdim=True)

def lp(x):
    return x.clamp_min(torch.finfo(x.dtype).tiny).log()

def calibration(m):
    with gzip.open(CORPUS,'rt',encoding='utf8') as f:
        poems = [json.loads(next(f)) for _ in range(FIT+VAL)]
    gate(len(set(poems))==len(poems) and all(len(s)==T+1 and s.startswith('~') and 1 not in m.encode(s) for s in poems),
         f'D47 untouched fit {FIT} validation {VAL} complete disjoint poems; seeds 4700001..{4700000+len(poems)}')
    gate(all(poems[i]==poem(m,4700001+i) for i in [0,FIT]), 'fit and validation first poems replay via stock')
    ids = torch.tensor([m.encode(s[:-1]) for s in poems])
    emb = m.embed.float()[ids]
    teacher = torch.empty(len(ids),T,VOC,dtype=torch.float32)
    for i in range(0,len(ids),B):
        teacher[i:i+B] = masked(m.forward(ids[i:i+B]).exp())
    rr = FitReader(m)
    A = torch.zeros(D+1,D,dtype=torch.float32)
    u,v = torch.zeros_like(A),torch.zeros_like(A)
    gen = torch.Generator().manual_seed(95001)
    def val():
        tot = 0.
        for j in range(FIT,FIT+VAL,B):
            z = slice(j,j+B)
            p,q = teacher[z],rr.read(emb[z],ids[z],A)
            tot += float((p*(lp(p)-lp(q))).sum(-1).double().sum())
        return tot / (VAL*T)
    rates = [.004,.003,.002,.001,.0007,.0003]
    vals = [val()]
    step,best,answer = 0,0,A.clone()
    for epoch,eta in enumerate(rates,1):
        for sel in torch.randperm(FIT,generator=gen).split(B):
            step += 1
            with torch.enable_grad():
                w = A.detach().requires_grad_()
                q = rr.read(emb[sel],ids[sel],w)
                loss = -(teacher[sel] * lp(q)).sum(-1).mean()
                g, = torch.autograd.grad(loss,[w])
            u.mul_(.9).add_(g,alpha=.1)
            v.mul_(.999).addcmul_(g,g,value=.001)
            A.addcdiv_(u/(1-.9**step), (v/(1-.999**step)).sqrt()+1e-8, value=-eta)
        vals.append(val())
        if vals[-1] < vals[best]:
            best,answer = epoch,A.clone()
    prior = [.416612,.231285,.227038,.225511,.224717,.223403,.223117]
    err = max(abs(a-b) for a,b in zip(prior,vals))
    out('D95 M/E replication KL epochs 0..6',*(f'{x:.6f}' for x in vals), 'selected',best,'max abs vs rounded anchor', f'{err:.3g}')
    gate(best==6 and err<1e-5, 'diagnostic anchor; float32 fit only, Adam seed 95001, batch',B,'steps',step,'LR',rates)
    return answer.double(),poems

# Terminal rows. Both S and V recompute both blocks on the actual input. E does not.
def body(m,ids):
    h = m.embed[ids]
    for level in range(2):
        prefix=f'layers.{level}'
        x = rms_norm(h)
        add = 0
        for l in range(2):
            head=prefix+f'.heads.{l}'
            a=m._scores(x,head,l).softmax(-1)
            add = add + a @ (x @ m.W[head+'.v'].T) @ m.W[head+'.o'].T
        h = h+add
        h = h + (rms_norm(h) @ m.W[prefix+'.first'].T).relu() @ m.W[prefix+'.second'].T
    return rms_norm(h)

def mix(ids,logits,scores):
    both = torch.cat((logits,scores),-1).softmax(-1)
    v,c = both.split((VOC,ids.shape[1]),dim=-1)
    return v.scatter_add(2,ids[:,None,:].expand_as(c),c)

def terminal(m,x,ids,ix=None,pair=None,who='S'):
    # ix=None: every query; otherwise one query per example. Right padding is future-masked.
    lines = torch.arange(len(ids))[:,None]
    if ix is None:
        logits = x @ m.unembed.T + m.W['bias'][:ids.shape[1]]
        scores = m._scores(x,'pointer',2)
    else:
        logits = x[lines,ix] @ m.unembed.T + m.W['bias'][ix]
        scores = m._scores(x,'pointer',2)[lines,ix]
    raw = mix(ids,logits,scores)
    muted = logits.softmax(-1) if who=='S' else None
    eq = None
    if pair is not None:
        assert ix is not None and (pair >= 1).all() and (pair < ix).all()
        # Explicitly reconstruct just these two scores, then symmetrize only their shifted halves.
        q = x[lines,ix] @ m.W['pointer.q'].T
        k1 = x[lines,pair-1] @ m.W['pointer.k'].T
        k2 = x[lines,pair] @ m.W['pointer.k'].T
        a = (q[:,:,:D//2]*k1[:,:,:D//2]).sum(-1)/math.sqrt(D)
        b = (q[:,:,D//2:]*k2[:,:,D//2:]).sum(-1)/math.sqrt(D) + m.W['position.2'][ix,pair]
        old = scores.scatter(2,pair[:,None,:],(a+b)[:,None,:])
        close(old,scores,who+' grid pointer reconstruction')
        close(mix(ids,logits,old),raw,who+' grid unpatched')
        new = scores.scatter(2,pair[:,None,:],(a.mean(-1,keepdim=True)+b)[:,None,:])
        eq = mix(ids,logits,new)
    return raw,muted,eq

class Off:
    def __init__(self,m):
        self.W,self.c,self.embed,self.unembed = m.W,m.c,m.embed,m.unembed
    def _scores(self,h,name,i):
        a = Daughter._scores(self,h,name,i)
        return torch.full_like(a,-torch.inf) if name=='pointer' else a

class Evaluator:
    def __init__(self,m,A):
        self.m=m
        self.off=Off(m)
        self.z = rms_norm(m.embed + (m.embed @ A[:-1] + A[-1]))
        self.ties=torch.zeros(5,dtype=torch.long)
    def __call__(self,ids,ix=None,pair=None,check=False):
        m = self.m
        s,v,se = terminal(m,body(m,ids),ids,ix,pair,'S')
        e,_,ee = terminal(m,self.z[ids],ids,ix,pair,'E')
        if check:
            for name,obj,p in [('S',m,s),('V',self.off,v)]:
                ref=Daughter.forward(obj,ids).exp()
                if ix is not None:
                    ref=ref[torch.arange(len(ids))[:,None],ix]
                close(p,ref,name+' unmasked vs reference')
                close(masked(p),masked(ref),name+' masked vs reference')
                assert torch.equal(masked(p).argmax(-1),masked(ref).argmax(-1))
        return [s,v,e]+([se,ee] if pair is not None else [])
    def record(self,ps):
        prob,win=[],[]
        for i,p in enumerate(ps):
            q=masked(p)
            close(q.sum(-1),torch.ones_like(q[...,0]),'probability sum')
            assert (q>=0).all() and (q[...,LF]>0).all() and (q[...,LF]<1).all() and (q[...,1]==0).all()
            top=q.topk(2,-1).values
            self.ties[i]+=int((top[...,0]==top[...,1]).sum())
            prob.append(q[...,LF].clone())
            win.append(q.argmax(-1).short())
        return torch.stack(prob,-1),torch.stack(win,-1)
    def check_causal(self,rows):
        base = self(rows,check=True)
        for t in [1,3,14,37,54,79]:
            short = self(rows[:,:t],check=True)
            for k,x,y in zip(REAL,base,short):
                close(x[:,:t],y,k+' short prefix')
        out('short vs full prefix and stock/off parity checked 1 3 14 37 54 79')

# Incremental batched generation preserves stock per-seed torch.multinomial streams.
# Keep each projected key's first half at the NEXT slot; the copied token itself is not shifted.
def generate(m,seeds):
    n=len(seeds)
    tokens = torch.zeros((n,T+1),dtype=torch.long)
    runs=[torch.Generator().manual_seed(s) for s in seeds]
    keys = torch.zeros(5,n,T+1,D,dtype=DT)
    vals = torch.empty(4,n,T,D,dtype=DT)
    ps = torch.empty(n,T,VOC,dtype=DT)
    W=m.W
    def scores(x,label,j,pos):
        k=x @ W[label+'.k'].T
        keys[j,:,t+1,:D//2]=k[:,:D//2]
        keys[j,:,t,D//2:]=k[:,D//2:]
        q=x @ W[label+'.q'].T
        return (torch.bmm(keys[j,:,:t+1],q[:,:,None]).squeeze(-1)/math.sqrt(D)+W[f'position.{pos}'][t,:t+1])
    for t in range(T):
        h=m.embed[tokens[:,t]]
        for l in range(2):
            x=rms_norm(h)
            delta=0
            for i in range(2):
                label=f'layers.{l}.heads.{i}'
                j=2*l+i
                a=scores(x,label,j,i).softmax(-1)
                vals[j,:,t]=x @ W[label+'.v'].T
                delta=delta+torch.bmm(a[:,None,:],vals[j,:,:t+1]).squeeze(1) @ W[label+'.o'].T
            h=h+delta
            h=h+(rms_norm(h) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T
        x=rms_norm(h)
        v=x @ m.unembed.T+W['bias'][t]
        pointer=scores(x,'pointer',4,2)
        p=mix(tokens[:,:t+1],v[:,None,:],pointer[:,None,:]).squeeze(1)
        ps[:,t]=p
        lp0=p.log()/TEMP
        lp0[:,1]=-torch.inf
        tokens[:,t+1]=torch.cat([torch.multinomial(a,1,generator=g) for a,g in zip(lp0.softmax(-1),runs)])
    return tokens,ps

def fresh(m,evalr,fitpoems):
    data=[]; probs=[]; wins=[]
    for start in range(0,N,64):
        x,p=generate(m,range(FIRST+start,FIRST+min(start+64,N)))
        ids=x[:,:T]
        if start==0:
            evalr.check_causal(ids[:5])
        stock=m.forward(ids).exp()
        close(p,stock,'incremental vs stock all test rows')
        ps=evalr(ids,check=(start==0))
        close(ps[0],stock,'S on all test rows')
        q,w=evalr.record(ps)
        data.extend(x.tolist()); probs.append(q); wins.append(w)
    texts=[m.decode(row) for row in data]
    overlap=len(set(texts)&set(fitpoems))
    gate(len(data)==N and all(len(row)==T+1 and row[0]==0 and 1 not in row for row in data) and overlap==0,
         'test disjoint; overlap',overlap,'internal repeats',N-len(set(texts)),'test seeds',FIRST,'through',FIRST+N-1)
    replay=[0,1,N//2-1,N//2,N-2,N-1]
    gate(all(poem(m,FIRST+i)==texts[i] for i in replay),f'{len(replay)}/{len(replay)} full stock replays incl. first and last')
    rows=torch.tensor(data,dtype=torch.int16)
    status(f'fresh stock ~ + {T} temp={TEMP}: {N} poems {N*T} steps; token int16 array SHA256',hashlib.sha256(array('h',rows.flatten().tolist()).tobytes()).hexdigest())
    return rows,torch.cat(probs),torch.cat(wins)

# Each quartet is ordered by LF placement then alignment. R and I are absolute indices.
# metadata columns: source, t, query, R, I, sham, original cell (-1 synthetic), equal gap, d or k.
def quartet(x,r,i,match,foil,other,sham=False):
    q=x[-1]
    assert r!=i and abs(r-i)>=3 and 2<=min(r,i) and max(r,i)<len(x)-1
    assert match!=foil and (match==q)==(not sham) and foil!=q and other!=LF
    vs=[]
    for target,non in [(r,i),(i,r)]:
        for yes in (True,False):
            y=x.copy()
            y[target],y[non]=LF,other
            y[target-1],y[non-1]=(match,foil) if yes else (foil,match)
            assert y[-1]==q and (y[target-1]==q)==(yes and not sham)
            assert (y[non-1]==q)==((not yes) and not sham)
            vs.append(y)
    for j,k,u,v in [(0,1,r-1,i-1),(2,3,r-1,i-1),(0,3,r,i),(1,2,r,i)]:
        z=vs[j].copy(); z[u],z[v]=z[v],z[u]
        assert z==vs[k]
    return vs

def grids(m,rows):
    han={j for j,ch in enumerate(m.vocab) if '\u4e00'<=ch<='\u9fff'}
    bad={0,LF,m.id[' ']}
    cm=[]; cx=[]; nm=[]; nx=[]
    n=54
    for s,article in enumerate(rows.tolist()):
        words=[a for a in article[16:] if a in han]
        if len(words)>=38:
            d=3+s%2
            base=article[:16]+words[:38]
            old,new=n-3*d,n-2*d
            assert len(base)==n and n-9*d>=16
            for query,other in ((DOT,Q),(Q,DOT)):
                census=None
                for R,I in ((old,new),(new,old)):
                    y=base.copy(); y[-1]=query
                    y[n-6*d]=LF
                    early,late=n-9*d,n-4*d
                    y[early],y[late]=((LF,base[late]) if R==old else (base[late],LF))
                    fixed=[j for j in range(16,n) if y[j]==LF]
                    for sham in [0,1]:
                        y[n-5*d]=query if sham else BANG
                        mh=BANG if sham else query
                        vs=quartet(y,R,I,mh,other,base[new],bool(sham))
                        if not sham:
                            real=vs
                        for j,z in enumerate(vs):
                            if sham:
                                a=real[j].copy(); b=R-1 if j in (0,3) else I-1
                                a[b],a[n-5*d]=a[n-5*d],a[b]
                                assert z==a
                            if census is None:
                                census=sorted(z)
                            assert sorted(z)==census and z[:16]==article[:16] and z[-1]==query
                            br=[idx for idx in range(n) if z[idx]==LF][-3:]
                            assert br[:2]==fixed and br[2]==(R if j<2 else I)
                            gaps=[b-a for a,b in zip(br,br[1:]+[n])]
                            assert (len(set(gaps))==1)==(j<2)
                        cm.append((s,n-1,query,R,I,sham,-1,1,d)); cx.append(vs)
        # Selection below only uses the prefix through t; no score or future token.
        prev=[]
        for t in range(T):
            q=article[t]
            if q==LF:
                prev.append(t); continue
            if not prev or q in bad: continue
            b=prev[-1]
            if b<2 or article[b-1] in bad: continue
            def valid(i):
                return (i>=2 and i<=t-3 and article[i] in han and article[i-1] not in bad and
                        ((article[i-1]==q)!=(article[b-1]==q)))
            for k in range(3,11):
                if not (valid(b-k) and valid(b+k)): continue
                src=article[:t+1]
                exact=int(len(prev)>=2 and b-prev[-2]==t+1-b)
                for j in (b-k,b+k):
                    orig=int(article[b-1]!=q)
                    foil=article[b-1] if orig else article[j-1]
                    vs=quartet(src,b,j,q,foil,article[j])
                    assert vs[orig]==src and all(sorted(v)==sorted(src) for v in vs)
                    nm.append((s,t,q,b,j,0,orig,exact,k)); nx.append([row+[0]*(T-t-1) for row in vs])
                break
    def arr(metas,grids,n):
        meta=torch.tensor(metas,dtype=torch.long).reshape(-1,9)
        xs=torch.tensor(grids,dtype=torch.int16).reshape(-1,4,n)
        assert len(meta)==len(xs) and torch.sum(meta[:,3]>meta[:,4])*2==len(meta)
        return meta,xs
    c,xc=arr(cm,cx,n); a,xa=arr(nm,nx,T)
    nd=len(torch.unique(c[:,0]))
    gate(len(c)==8*nd and (c[:,5]==0).sum()==4*nd,
         'controlled: exact counts current layout spacing pair/sham swaps; equal orientation exposure')
    status(f'controlled n={n} donors={nd} excluded={N-nd} d3={(c[:,8]==3).sum()//8} d4={(c[:,8]==4).sum()//8} quartets={len(c)} rows={len(c)*4} real={len(c)*2} sham={len(c)*2}')
    out('controlled construction: first 16 untouched, 38 Han, gaps (6 or 9) and (8 or 12), one template per eligible source')
    gate(len(a)%2==0,'native: original recovered, counts, current, symmetric targets, swaps')
    status(f'native eligible prefixes={len(a)//2} distinct poems={len(torch.unique(a[:,0]))} quartets={len(a)} rows={len(a)*4} exactly spaced prefixes={a[:,7].sum()//2} original aligned prefixes={(a[:,6]==0).sum()//2}')
    out('controlled real simple example, first donor, all cells (⏎ LF, ␠ space)')
    for j in range(min(8,len(c))):
        s,t,q,r,i,sh,_,_,d=c[j]
        for name,ids in zip(CELLS,xc[j]):
            out(f'seed={FIRST+s} d={d} R={r} I={i} sham={sh} {name}',m.decode(ids).replace('\n','⏎').replace(' ','␠'))
    return c,xc,a,xa

def evaluate_grid(reader,meta,x,control):
    n=len(meta)
    prob=torch.empty((n,4,5 if control else 3),dtype=DT)
    win=torch.empty(prob.shape,dtype=torch.int16)
    for begin in range(0,n,16):
        ix=slice(begin,begin+16)
        part=x[ix].long().flatten(0,1)
        info=meta[ix].repeat_interleave(4,dim=0)
        t=info[:,1:2]
        pair=info[:,3:5] if control else None
        ps=reader(part,t,pair,check=begin in (0,16) or begin+16>=n)
        p,w=reader.record(ps)
        prob[ix]=p.reshape(-1,4,p.shape[-1]); win[ix]=w.reshape(-1,4,w.shape[-1])
        if begin==0:
            for j in range(min(4,len(part))):
                end=int(t[j,0])+1
                ref=reader(part[j:j+1,:end],check=True)
                for name,q,r in zip(REAL,ps,ref):
                    close(q[j,0],r[0,-1],name+' grid vs stand-alone')
        if control and begin and begin%4096==0:
            print('controlled quartets evaluated',begin,flush=True)
    return prob,win

# Whole-poem bootstrap. First row always original, remaining rows paired resamples.
class Boot:
    def __init__(self):
        rng=torch.Generator().manual_seed(SEED)
        self.w=torch.ones((REPS+1,N),dtype=torch.float64)
        for row in self.w[1:]:
            row[:]=torch.bincount(torch.randint(N,(N,),generator=rng),minlength=N)
        assert (self.w.sum(1)==N).all()
        out(f'central 95% percentile CI; {REPS} paired whole-poem replicates seed={SEED}; diagnostic fixed; unadjusted')
    def totals(self,s,mat):
        a=torch.zeros((N,mat.shape[1]),dtype=DT)
        a.index_add_(0,s,mat.double())
        return self.w @ a
    def means(self,s,mat):
        den=self.w @ torch.bincount(s,minlength=N).double()
        return ratio(self.totals(s,mat),den[:,None])

def ratio(a,b):
    return torch.where(b>0,a/b,torch.nan)

def ci(x):
    b=x[1:]
    if not torch.isfinite(b).all():
        return torch.nan,torch.nan
    return tuple(torch.quantile(b,torch.tensor([.025,.975],dtype=DT)).tolist())

def info(x,unit='nat'):
    lo,hi=ci(x)
    def f(z):
        if not math.isfinite(z): return 'NA'
        if unit=='pct': return f'{z*100:.2f}%'
        return f'{z:+.5f}'
    return f'{f(x[0])} [{f(lo)}, {f(hi)}]'

def confusion(label,s,ref,guesses,boot=None):
    ref=ref.ravel(); s=s.ravel()
    assert s.shape==ref.shape and ref.dtype==torch.bool
    out('CALL',label,f'rows={len(s)} poems={len(torch.unique(s))} reference positives={ref.sum()}')
    rtn={}
    for key,guess in guesses.items():
        p=guess.ravel()
        assert p.shape==ref.shape and p.dtype==torch.bool
        z=p&ref
        tp=z.sum(); fp=p.sum()-tp; fn=ref.sum()-tp; tn=len(p)-tp-fp-fn
        pospoems=len(torch.unique(s[ref])); predpoems=len(torch.unique(s[p]))
        if boot is not None:
            a,b,c=boot.totals(s,torch.column_stack([z,p,ref])).T
            pr,rc=ratio(a,b),ratio(a,c)
            enough=min(p.sum(),ref.sum())>=100 and min(pospoems,predpoems)>=30
            rtn[key]=(pr,rc,enough)
            pr,rc=info(pr,'pct'),info(rc,'pct')
        else:
            pr=f'{tp/p.sum()*100:.2f}%' if p.any() else 'NA'
            rc=f'{tp/ref.sum()*100:.2f}%' if ref.any() else 'NA'
        out(f' {key} predicted={p.sum()} TP={tp} FP={fp} FN={fn} TN={tn} precision={pr} recall={rc} positive-poems pred/ref={predpoems}/{pospoems}')
    return rtn

def untouched(m,rows,p,w,boot):
    out('\nUNTOUCHED: all steps; LF winner of S is reference unless explicitly marked sampled.')
    ids=rows[:,:T]; draw=rows[:,1:]; s=torch.broadcast_to(torch.arange(N)[:,None],ids.shape)
    past=torch.zeros_like(ids,dtype=torch.bool)
    for i,row in enumerate(ids.tolist()):
        seen=set()
        for j,ch in enumerate(row):
            if ch==LF and j: seen.add(row[j-1])
            past[i,j]=ch in seen
    ref=w[...,0]==LF
    allg={name:w[...,k]==LF for k,name in enumerate(REAL)}
    pred={'E':allg['E'],'V':allg['V'],'ever-current-LF':past}
    for k,name in enumerate(REAL):
        out(f'{name} meanP={p[...,k].mean():.6f} calls={allg[name].sum()} rate={allg[name].double().mean()*100:.2f}%')
    rates=confusion('untouched.ALL vs S',s,ref,pred,boot)
    confusion('untouched.ALL vs sampled',s,draw==LF,allg,boot)
    for name,q in [('after-stop',ids==DOT),('after-question',ids==Q),('other-current',(ids!=DOT)&(ids!=Q)),('previous-LF',(ids==LF).cumsum(1)>0)]:
        confusion('untouched.'+name+' vs S',s[q],ref[q],{k:v[q] for k,v in pred.items()})
    out('untouched S LF winners:',int(ref.sum()),'lost if muted:',int((ref&~allg['V']).sum()),f'{(~allg["V"][ref]).double().mean()*100:.2f}%',
        'current 。',int((ref&(ids==DOT)).sum()),'current ？',int((ref&(ids==Q)).sum()),'other',int((ref&(ids!=DOT)&(ids!=Q)).sum()))
    return rates['E']

def grid_calls(label,meta,p,w,boot=None,control=False):
    if not len(meta): return {}
    s=torch.broadcast_to(meta[:,0:1],w.shape[:2])
    ref=w[:,:,0]==LF
    guesses={k:w[:,:,idx]==LF for idx,k in [(2,'E'),(1,'V')]}
    if control:
        guesses['match-rule']=torch.broadcast_to(torch.tensor([1,0,1,0],dtype=torch.bool),s.shape)
        guesses['regular-rule']=torch.broadcast_to(torch.tensor([1,1,0,0],dtype=torch.bool),s.shape)
    out('\nCELL MEANS',label,'mean Y (nats), mean p(LF), LF wins')
    for j,cell in enumerate(CELLS):
        for k,name in enumerate(READERS[:p.shape[-1]]):
            vals=p[:,j,k]
            out(f' {cell} {name} Y={logit(vals).mean():+.5f} meanP={vals.mean():.6f} calls={(w[:,j,k]==LF).sum()}/{len(meta)} ({(w[:,j,k]==LF).double().mean()*100:.2f}%)')
    ret={}
    for nm,g in [('all',slice(None)),('conflict',slice(1,3)),*list(zip(CELLS,range(4)))]:
        ret[nm]=confusion(label+'.'+nm+' vs S',s[:,g],ref[:,g],{k:v[:,g] for k,v in guesses.items()},boot if nm in ('all','conflict') else None)
    return ret

def logit(p):
    return torch.log(p)-torch.log1p(-p)

def effects(label,meta,p,boot):
    if len(meta)==0:
        out('EFFECT',label,'NONE'); return {}
    s=meta[:,0]
    direction=torch.where(meta[:,3]>meta[:,4],1.,-1.) # +1 if regular/original LF site is newer
    rm,ru,im,iu=logit(p).unbind(1)
    A=(rm+im-ru-iu)*.5; P=(rm+ru-im-iu)*.5; C=im-ru
    assert torch.allclose(C,A-P,rtol=0.,atol=1e-12)
    names=READERS[:p.shape[-1]]
    out(f'\nEFFECT {label} quartets={len(meta)} poems={len(torch.unique(s))} R-newer={int((direction>0).sum())}')
    stats={}
    for j,name in enumerate(names):
        mat=torch.column_stack([v[:,j] for v in [A,P,C,rm-ru,im-iu,P*direction[:,None]]])
        keys=['A','P','C','A_R','A_I','newer']
        stats[name]=dict(zip(keys,boot.means(s,mat).T))
        out(' '+name,*[k+'='+info(x) for k,x in stats[name].items()])
    for k in ('A','P','C'):
        out(' paired E-S',k,info(stats['E'][k]-stats['S'][k]))
    signs=torch.where(torch.abs(C)>1e-9,torch.sign(C),0.)
    sc=signs[:,0]; ec=signs[:,2]
    summary={'C_S_positive':sc>0,'C_V_positive':signs[:,1]>0,'C_E_positive':ec>0,
             'sameSign':(ec==sc)&(sc!=0),'alwaysPositive':sc>0,'newerLF':sc==-direction,
             'MAE':torch.abs(C[:,0]-C[:,2])}
    extra=boot.means(s,torch.column_stack(list(summary.values()))).T
    for nm,x in zip(summary,extra):
        stats[nm]=x
        out(' '+nm,info(x,'nat' if nm=='MAE' else 'pct'))
    out(' C ties S V E',*((signs[:,:3]==0).sum(0).tolist()))
    return stats

def verdict(tabs,mains,shams,nat,stress,supported):
    out('\nPREREGISTERED BARS: confidence bounds apply to pooled differences. Template-count floor met:',supported)
    def check(label,x,cut,upper=False,strict=False,unit='nat',power=True):
        test=ci(x)[int(upper)]
        ok=test<=cut if upper else (test>cut if strict else test>=cut)
        word=('PASS' if ok else 'FAIL') if power and math.isfinite(test) else 'INCONCLUSIVE'
        out(label,info(x,unit),'upper <=' if upper else ('lower >' if strict else 'lower >='),cut,word)
        return word
    def cue(reader,name):
        a=mains[reader]['A']; p=mains[reader]['P']; b=shams[reader]['A']
        z=[check(name+' '+reader+' A-|P|',a-abs(p),.50,power=supported),
           check(name+' '+reader+' A-|Asham|',a-abs(b),.50,power=supported)]
        for k in ['older','newer','stop','question']:
            z.append(check(name+' '+reader+' C '+k,tabs[k][reader]['C'],0.,strict=True,power=supported))
        return z
    h1=cue('S','H1')
    v=abs(mains['V']['A'])
    h2=[check('H2 S A-|V A|',mains['S']['A']-v,.50,power=supported),check('H2 |V A|',v,.50,upper=True,power=supported)]
    h3=cue('E','H3')+[check('H3 same sign',mains['sameSign'],.80,unit='pct',power=supported)]
    h4=[]
    for name,(pr,rc,power) in [('untouched',nat),('conflict',stress)]:
        for metric,x in [('precision',pr),('recall',rc)]:
            h4.append(check('H4 '+name+' '+metric,x,.80,unit='pct',power=power and (name=='untouched' or supported)))
    for k in ('S','V','E'):
        lo,hi=ci(mains[k]['P'])
        out(k,'net P within +/-0.10 by 95% interval:',bool(lo>=-.10 and hi<=.10))
    for k in ['S','E']:
        out(k,'paired A minus shifted-half-equalized A',info(mains[k]['A']-mains[k+'_eq']['A']))
    marks=['PASS' if set(res)=={'PASS'} else ('INCONCLUSIVE' if 'INCONCLUSIVE' in res else 'FAIL') for res in [h1,h2,h3,h4]]
    count=marks.count('PASS')
    result='SUPPORTED' if count==4 else ('REFUTED' if not count else 'PARTIALLY SUPPORTED')
    status(f'VERDICT {result} {count}/4 H1 H2 H3 H4',*marks)

def summarize(m,rows,np0,nw,c,cp,cw,a,ap,aw):
    boot=Boot()
    natural=untouched(m,rows,np0,nw,boot)
    out('\nCONTROLLED: R=regular, I=irregular, M=match, U=unmatched. Sham M is ! (！), NOT a match.')
    out('A=matched minus unmatched; P=regular minus irregular; C=IM-RU=A-P; A_R=RM-RU; A_I=IM-IU. newer=newer LF minus older LF.')
    out('S_eq,E_eq average the two targets\' predecessor-half scores only, before mixing. MAE=mean absolute E-S conflict difference.')
    rr=c[:,5]==0; sh=~rr
    assert torch.equal(c[rr,:5],c[sh,:5])
    stress=grid_calls('real',c[rr],cp[rr],cw[rr],boot,True)['conflict']['E']
    grid_calls('sham',c[sh],cp[sh],cw[sh],boot,True)
    grid_calls('pooled-control',c,cp,cw,boot)
    stats={}
    for k,keep in [('all',rr),('older',rr&(c[:,3]<c[:,4])),('newer',rr&(c[:,3]>c[:,4])),('stop',rr&(c[:,2]==DOT)),('question',rr&(c[:,2]==Q)),('d3',rr&(c[:,8]==3)),('d4',rr&(c[:,8]==4))]:
        stats[k]=effects('real.'+k,c[keep],cp[keep],boot)
        b=sh & torch.roll(keep,1)
        assert torch.equal(c[keep,:5],c[b,:5])
        stats['sham_'+k]=effects('sham.'+k,c[b],cp[b],boot)
        if k in ('older','newer','stop','question'):
            g=c[keep]; r=cw[keep,1:3]
            ss=torch.broadcast_to(g[:,0:1],r.shape[:2])
            confusion('real.'+k+'.conflict vs S',ss,r[...,0]==LF,{'E':r[...,2]==LF,'V':r[...,1]==LF},boot)
    if len(a):
        out('\nNATIVE TRANSFER: R=original, I=displaced; conflict here means IM vs RU, not necessarily a regular layout.')
        u=torch.arange(0,len(a),2)
        s,t=a[u,0],a[u,1]
        confusion('native.untouched unique eligible prefixes vs S',s,nw[s,t,0]==LF,{'E':nw[s,t,2]==LF,'V':nw[s,t,1]==LF},boot)
        grid_calls('native',a,ap,aw,boot)
        effects('native.all',a,ap,boot)
        for label,keep in [('exact',a[:,7]==1),('stop',a[:,2]==DOT),('nonstop',a[:,2]!=DOT),('R-older',a[:,3]<a[:,4]),('R-newer',a[:,3]>a[:,4])]:
            effects('native.'+label,a[keep],ap[keep],boot)
            if label=='exact': grid_calls('native.exact',a[keep],ap[keep],aw[keep])
    verdict(stats,stats['all'],stats['sham_all'],natural,stress,len(torch.unique(c[:,0]))>=1000)

def main():
    global BANG
    status('D145 | 2026-12-27 | daughter-eim1 | stock S, pointer-muted V, tuned full embedding E | D95-v follow-up')
    for file,pin in PIN.items(): gate(sha(file)==pin,'start SHA256',file.name,pin)
    for f in [Path(__file__),HERE.parents[1]/'tools/common.py',WEIGHTS.parents[2]/'daughter.py',WEIGHTS.with_name('config.json')]:
        out('SOURCE',f.name,sha(f))
    m=load(threads=1)
    torch.set_grad_enabled(False)
    gate(torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==DT,'CPU threads=1 torch',torch.__version__,'python',sys.version.split()[0])
    gate(tuple(m.c[k] for k in ('vocab','width','layers','heads','period'))==(VOC,D,2,2,128) and m.embed.shape==(VOC,D) and len(m.id)==VOC,
         '384-token, 128-wide, 2-block, 2-head shape; 128 context')
    BANG=m.id['！']
    gate(m.encode('~＊。\n？')==[0,1,DOT,LF,Q] and len(set(m.encode('~＊。\n？！ ')))==7,
         'vocab ~ ＊ 。 LF ？ ！ space',m.encode('~＊。\n？！ '))
    versions={k:w._version for k,w in m.W.items()}
    status('calibration on untouched stock D47 training/validation poems only')
    A,poems=calibration(m)
    reader=Evaluator(m,A)
    status('new stock sample')
    rows,p,w=fresh(m,reader,poems)
    c,xc,a,xa=grids(m,rows)
    status('scoring controlled quartets')
    cp,cw=evaluate_grid(reader,c,xc,True)
    status('scoring direct swaps of native prefixes')
    ap,aw=evaluate_grid(reader,a,xa,False)
    if len(a):
        idx=torch.arange(len(a))
        err=abs(ap[idx,a[:,6]]-p[a[:,0],a[:,1]]).max()
        gate(err<=EPS and torch.equal(aw[idx,a[:,6]],w[a[:,0],a[:,1]]),'all native original cells vs unedited; max abs LF probability error',f'{err:.3g}','identical winners')
    for k,v in sorted(WORST.items()): out('max abs',k,f'{v:.3g}')
    gate(max(WORST.values())<EPS,'all numerical checks within',EPS)
    out('top ties (first ID wins; S V E all calls incl. native original repeats; S_eq E_eq controlled only)',reader.ties.tolist())
    torch.save(dict(poems=rows,p=p,w=w,cm=c,cx=xc,cp=cp,cw=cw,am=a,ax=xa,ap=ap,aw=aw),'scores.pt')
    out('scores.pt SHA256',sha('scores.pt'))
    out('poems test IDs incl. final draw; prefix length t+1. p=P(LF), w=winner ID. c=controlled a=native; x=grid input (native right-padded with 0); m=metadata.')
    out('m: zero-based poem index,t,query id,R,I,sham,original cell (-1 if forced),equal gap flag,d or k. Grid order RM RU IM IU. Reader order S V E [S_eq E_eq].')
    summarize(m,rows,p,w,c,cp,cw,a,ap,aw)
    ritual=poem(m,20261227)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    out('\nRitual stock seed 20261227 bare ~ 80 draws 0.85 poem.txt SHA256',sha('poem.txt'))
    out(ritual)
    gate(all(not w.requires_grad and w.grad is None and w._version==versions[k] for k,w in m.W.items()),'frozen model tensor versions unchanged; no model gradients')
    for file,pin in reversed(list(PIN.items())): gate(sha(file)==pin,'end SHA256',file.name,pin)
    status('D145 COMPLETE | integrity gates passed')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as log:
        try:
            main()
        except Exception:
            traceback.print_exc(file=log)
            raise
