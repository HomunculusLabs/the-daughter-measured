"""D97. Run with the campaign dpy in this directory. No external writes.

Weights are never saved. Column edits are evaluated by projection in batches,
checked against Daughter instances built from independent in-memory copies.
Vectorized generation and last-token fan-out use the KV strategy in D52.
"""
import sys
sys.dont_write_bytecode = True
import contextlib
import gzip
import hashlib
import math
import os
from pathlib import Path
import time
import traceback
import warnings
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, Daughter, load
import torch as t
import torch.nn.functional as F

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
t.set_num_threads(1)
START = time.monotonic()
WEIGHT = Path(WDIR) / 'model.safetensors'
CORPUS = HERE.parent / '20261225-wave7-D52/corpus.txt.gz'
SHEET = HERE.parent / '20261224-wave2-D15/sheet.tsv'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ARCHIVE = 'b2d019d4a7f7885e3d899ede17cba27590b50c0a568517bcbad269a2d2a76edb'
T = 0.85
FIRST, N, L = 9700001, 1024, 80
EPS = 1e-10
PERMS = 4999

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rng(offset=0):
    return t.Generator().manual_seed(20261225 + offset)

def progress(msg):
    print(f'D97 [{time.monotonic()-START:.1f}s] {msg}', file=sys.stderr, flush=True)

def gate(name, passed, facts=''):
    print('GATE', name, 'PASS' if passed else 'FAIL', facts, flush=True)
    if not passed:
        raise RuntimeError(name + ': ' + str(facts))

def maximum(a):
    return float(a.abs().max())

def med(a):
    return float(t.quantile(a.double(), .5))

def put(ch):
    return ch.replace('\n','⏎').replace(' ','␣')

def setup():
    global m, W, D, V, ID, C, STAR, I, M, J, COUNT, cards, E, U, DELTA, BIAS, NEAR, WD, HEADS, catvec, outcat
    print('D97 teaching by card | Daughter EIM-1 | 20261225-burn-D97 | 2026-12-25 EST')
    print('PREREG.md sha256 before', digest(HERE/'PREREG.md'))
    print('Original registration sha256',digest(HERE/'PREREG-as-registered.md'))
    print('First attempt stopped: R check indexed 記 instead of 歲 for partial cards. Receipt blocked-output.txt',digest(HERE/'blocked-output.txt'))
    print('analyze.py sha256', digest(HERE/'analyze.py'))
    gate('sha256 before', digest(WEIGHT)==SHA, digest(WEIGHT))
    gate('D52 archive', digest(CORPUS)==ARCHIVE, digest(CORPUS))
    m = load(threads=1)
    W, V, ID = m.W, m.vocab, m.id
    D, BIAS = W['descriptors'], W['bias']
    WD = {k:v.T.contiguous() for k,v in W.items()}
    HEADS = [f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]
    C, STAR = ID['貓'], ID['＊']
    I = t.tensor([i for i,c in enumerate(V) if '\u4e00'<=c<='\u9fff' and c not in '貓幸'])
    M = len(I)
    J = t.arange(M)
    real_counts = BIAS[0].exp()*(57714/384)-1
    COUNT = real_counts.round().long()
    prior = {}
    for s in SHEET.read_text().splitlines():
        if not s.startswith('#'):
            ch, raw, *_ = s.split('\t')
            prior[ch] = int(raw) - 1
    gate('stock', t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and D.shape==(128,384),
         f'torch {t.__version__} threads={t.get_num_threads()} nice={os.nice(0)} CPU float64 128 rows 384 characters')
    gate('census', int(COUNT.sum())==57330 and maximum(real_counts-COUNT)<1e-3 and (BIAS==BIAS[0]).all() and
         all(prior[put(c)]==int(COUNT[i]) for i,c in enumerate(V)) and set((COUNT==0).nonzero().flatten().tolist())=={C, ID['幸']}
         and M==374 and int(COUNT[I].min())>0, f'D15 minus 1: {len(prior)}/384 D17 total={int(COUNT.sum())} zeros=貓幸 donors={M} bias_constant=True')
    print(f'貓 id={C} count={int(COUNT[C])} bias={float(BIAS[0,C]):.9f} tags={(D[:96,C]>.3).nonzero().flatten().tolist()} input.word norm={float(W["input.word"][:,C].norm()):.7f} output.word norm={float(W["output.word"][:,C].norm()):.7f}')
    print('D52 anchor is a diagnostic. Original ID, census, input.word and output.word retained in every fork.')
    print('all = 0–127; tag = 0–95; sound = 96–127. Donor unchanged. No other weights copied into 貓.')
    base = D[:,C:C+1].expand(-1,M)
    cards = {'full':D[:,I].clone(), 'tag':t.cat([D[:96,I],base[96:]]), 'sound':t.cat([base[:96],D[96:,I]])}
    catvec, outcat = m.embed[C], m.unembed[C]
    E = {k:(W['input.word'][:,C:C+1]+W['input.meaning']@v).T.contiguous() for k,v in cards.items()}
    U = {k:(W['output.word'][:,C:C+1]+W['output.meaning']@v).T.contiguous() for k,v in cards.items()}
    DELTA = {k:((v-outcat)/T).T.contiguous() for k,v in U.items()}
    tag = F.normalize(cards['tag'][:96].T,dim=1)
    cos = tag@tag.T
    cos.fill_diagonal_(-t.inf)
    NEAR = t.argsort(cos,dim=1,descending=True,stable=True)[:,:10]
    print(f'Donor columns full unique={len(t.unique(cards["full"].T,dim=0))} tag unique={len(t.unique(cards["tag"].T,dim=0))} sound unique={len(t.unique(cards["sound"].T,dim=0))}')

def fork(j, arm):
    # Materialize a fork for direct verification and the named probes.
    w = {k:v.clone() for k,v in W.items()}
    cols = {'full':slice(None),'tag':slice(0,96),'sound':slice(96,None)}[arm]
    w['descriptors'][cols,C] = D[cols,I[j]]
    z = Daughter(w, {'config':m.c, 'vocab':V})
    diff = (z.W['descriptors']!=D).any(dim=0).nonzero().flatten().tolist()
    assert diff in ([],[C]) and all(t.equal(W[k],v) for k,v in z.W.items() if k!='descriptors')
    assert t.equal(z.W['descriptors'][:,C],cards[arm][:,j])
    assert maximum(z.embed[C]-E[arm][j])<1e-12 and maximum(z.unembed[C]-U[arm][j])<1e-12
    return z

def norm(x):
    return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()

def sampler(logp):
    z = logp/T
    z[...,STAR] = -t.inf
    return z.softmax(-1)

def direct(z, ids):
    return sampler(z.forward(ids))

def gen_batch(seeds):
    # D52-style stock.generate with independent generators; no window slides.
    b = len(seeds)
    seq = t.zeros((b,L+1),dtype=t.long)
    assert ID['~']==0
    keys = {n:t.zeros(b,L+1,128) for n in HEADS+['pointer']}
    vals = {n:t.empty(b,L,128) for n in HEADS}
    streams = [t.Generator().manual_seed(seed) for seed in seeds]
    def scores(x,n,index):
        k = x@WD[n+'.k']
        keys[n][:,i,64:] = k[:,64:]
        keys[n][:,i+1,:64] = k[:,:64]
        q = x@WD[n+'.q']
        return t.bmm(keys[n][:,:i+1],q.unsqueeze(-1)).squeeze(-1)/math.sqrt(128) + W[f'position.{index}'][i,:i+1]
    for i in range(L):
        x = m.embed[seq[:,i]]
        for l in range(2):
            h=norm(x)
            add=0
            for a in range(2):
                n=HEADS[2*l+a]
                att=scores(h,n,a).softmax(-1)
                vals[n][:,i]=h@WD[n+'.v']
                add=add+t.bmm(att[:,None,:],vals[n][:,:i+1])[:,0]@WD[n+'.o']
            x=x+add
            x=x+(norm(x)@WD[f'layers.{l}.first']).relu()@WD[f'layers.{l}.second']
        x=norm(x)
        both=t.cat([x@m.unembed.T+BIAS[i],scores(x,'pointer',2)],dim=1).softmax(-1)
        p=sampler(both[:,:384].scatter_add(1,seq[:,:i+1],both[:,384:]).log())
        for j,g in enumerate(streams):
            seq[j,i+1]=t.multinomial(p[j],1,generator=g)
    return seq

def trace(ids, keep=False, emb=None):
    # Causal forward before final logits. keep=True for many alternatives on one shared page.
    x=m.embed[ids] if emb is None else emb
    bank={}
    def scores(h,n,a):
        if keep:
            assert h.shape[0]==1
            k=h[0]@WD[n+'.k']
            k2=k.clone()
            k2[0,:64]=0
            k2[1:,:64]=k[:-1,:64]
            bank[n]=(k2,k[-1,:64])
        return m._scores(h,n,a)
    for l in range(2):
        h=norm(x)
        add=0
        for a in range(2):
            n=HEADS[2*l+a]
            v=h@WD[n+'.v']
            if keep: bank[n+'.v']=v[0]
            att=scores(h,n,a).softmax(-1)
            add=add+(att@v)@WD[n+'.o']
        x=x+add
        x=x+(norm(x)@WD[f'layers.{l}.first']).relu()@WD[f'layers.{l}.second']
    x=norm(x)
    return x,scores(x,'pointer',2),bank

def read_bank(ids):
    x,s,_=trace(ids)
    logits=x@m.unembed.T+BIAS[:ids.shape[1]]
    both=t.cat([logits,s],-1).softmax(-1)
    y=both[:,:,:384].scatter_add(2,ids[:,None,:].expand_as(s),both[:,:,384:])
    return x, sampler(y.log()), logits.softmax(-1)[:,:,C]

def fanout(prefix, emb, token, ucat):
    # Score many distinct last inputs against one stock prefix. ucat is each row's forked cat output.
    _,_,cache=trace(prefix[None],keep=True)
    i=len(prefix)
    assert i>0 and not (prefix==C).any()
    def score(h,n,a):
        prev,last=cache[n]
        k=h@WD[n+'.k']
        k[:,:64]=last
        q=h@WD[n+'.q']
        return t.cat([q@prev.T,(q*k).sum(1,keepdim=True)],dim=1)/math.sqrt(128) + W[f'position.{a}'][i,:i+1]
    x=emb
    for l in range(2):
        h=norm(x)
        add=0
        for a in range(2):
            n=HEADS[2*l+a]
            att=score(h,n,a).softmax(-1)
            v=att[:,:i]@cache[n+'.v']+att[:,i:]*(h@WD[n+'.v'])
            add=add+v@WD[n+'.o']
        x=x+add
        x=x+(norm(x)@WD[f'layers.{l}.first']).relu()@WD[f'layers.{l}.second']
    x=norm(x)
    z=x@m.unembed.T+BIAS[i]
    z[:,C]=(x*ucat).sum(1)+BIAS[i,C]
    both=t.cat([z,score(x,'pointer',2)],1).softmax(-1)
    ix=t.cat([prefix[None].expand(len(emb),-1),token[:,None]],1)
    return sampler(both[:,:384].scatter_add(1,ix,both[:,384:]).log())

def js(ch):
    return int((I==ID[ch]).nonzero().item())

def load_archive():
    with gzip.open(CORPUS,'rt',encoding='utf8') as f:
        return t.tensor([[ID[c] for c in line.rstrip('\n').replace('⏎','\n')] for line in f])

def check_generation(fresh, archive):
    assert fresh.shape==(N,L+1) and archive.shape==(4000,L+1)
    a,b=0,0
    for j in [0,193,417,589,813,N-1]:
        a+=int(m.generate('~',L,temperature=T,seed=FIRST+j)==m.decode(fresh[j].tolist()))
    for j in [0,1999,3999]:
        b+=int(m.generate('~',L,temperature=T,seed=5200001+j)==m.decode(archive[j].tolist()))
    gate('stock.generate',a==6 and b==3,f'{a}/6 fresh; {b}/3 held out D52')
    print(f'New bank: {N} poems, ~ plus {L}, T={T} mask ＊, seeds {FIRST}..{FIRST+N-1}, prefixes {N*L}; stock poems with 貓={int((fresh==C).any(1).sum())}')
    print('H bank: D52 4000 stock poems 5200001..5204000. New comparison only, not a blind corpus.')

def check_math(fresh):
    ids=fresh[(fresh!=C).all(1)][:9,:L]
    x,p,_=read_bank(ids)
    err=maximum(p-direct(m,ids))
    alt,fan,ratio=0.,0.,0.
    nedit=0
    for ix,ch in enumerate('愛名我妹紙聽'):
        j=js(ch)
        prefix=ids[ix,:1+ix*15]
        seq=t.cat([prefix,t.tensor([C])])[None]
        seqd=t.cat([prefix,I[j:j+1]])[None]
        emb=t.stack([m.embed[I[j]],catvec]+[E[k][j] for k in E])
        us=t.stack([outcat,outcat]+[U[k][j] for k in E])
        probs=fanout(prefix,emb,t.tensor([int(I[j]),C,C,C,C]),us)
        fan=max(fan,maximum(probs[0]-direct(m,seqd)[0,-1]),maximum(probs[1]-direct(m,seq)[0,-1]))
        for r,arm in enumerate(cards):
            z=fork(j,arm)
            nedit+=1
            y=direct(z,ids)
            c=t.sigmoid(t.logit(p[:,:,C])+x@DELTA[arm][:,j])
            alt=max(alt,maximum(c.log()-y[:,:,C].log()))
            fan=max(fan,maximum(probs[2+r]-direct(z,seq)[0,-1]))
            # Direct path log ratios for the first L-1 noncat draws of each page.
            gold=ids[:,1:,None]
            raw=(y[:,:-1].gather(2,gold).log()-p[:,:-1].gather(2,gold).log()).sum(1).flatten()
            via=(t.log1p(-c[:,:-1])-t.log1p(-p[:,:-1,C])).sum(1)
            ratio=max(ratio,maximum(via-raw))
    gate('reader, one-column fork, W, R, path reweight',max(err,alt,fan,ratio)<1e-9,
         f'forks {nedit}, other tensors and columns identical; maximum errors reader={err:.3e} W logp={alt:.3e} R prob={fan:.3e} prefix logLR={ratio:.3e}')

# Distances are stored as columns [stock, full (all donors), tag paired, sound paired].
# Rows always denote the trained target, so every wrong card is scored on the
# *same* positions and outcomes as the target's correct one.
def unpack_kl(a):
    return a[:,0],a[:,1:M+1],a[:,-2],a[:,-1]

def writing(fresh):
    dmass=t.zeros(2,M)
    dself=t.zeros_like(dmass)
    totals=t.zeros(2,M,M+3)
    loglik=t.zeros_like(totals)
    elig=t.zeros_like(dmass)
    prev_de=[]
    prior_diag=[]
    check=[]
    hits=[]
    prev=[]
    maxratio=0.
    sample=js('愛')
    for start in range(0,N,32):
        h= int(start>=N//2)
        ids=fresh[start:start+32,:L]
        b=len(ids)
        x,p,voc=read_bank(ids)
        catfree=(ids==C).cumsum(1)==0
        prev_de.append((ids[catfree]==ID['的']))
        prior_diag.append(voc[catfree])
        notseen=((ids[:,:,None]==I).cumsum(1)==0) & catfree[:,:,None]
        ok=notseen.flatten(0,1).double()
        elig[h]+=ok.sum(0)
        pd=p[:,:,I].flatten(0,1)
        y=pd*ok
        dmass[h]+=y.sum(0)
        dself[h]+=(y*pd.log()).sum(0)
        a=p[:,:,C].reshape(-1,1)
        logit=t.logit(a)
        xx=x.flatten(0,1)
        full=t.sigmoid(logit+xx@DELTA['full'])
        allp=t.cat([a,full],dim=1)
        totals[h,:,:M+1]+=ok.T@allp
        loglik[h,:,:M+1]+=y.T@allp.log()
        for col,arm in [(-2,'tag'),(-1,'sound')]:
            partial=t.sigmoid(logit+xx@DELTA[arm])
            totals[h,:,col]+=(ok*partial).sum(0)
            loglik[h,:,col]+=(y*partial.log()).sum(0)
        check.append(t.stack([ok[:,sample],pd[:,sample],a[:,0],full[:,sample],full[:,js('聽')]],1))
        # Exact importance correction up to (but NOT past) a first 貓. No d filter here.
        logstep=(t.log1p(-allp)-t.log1p(-a)).view(b,L,M+1)
        before=t.cat([t.zeros(b,1,M+1),logstep[:,:-1].cumsum(1)],1)
        ratio=before.exp()*catfree.unsqueeze(2)
        maxratio=max(maxratio,float(ratio.max()))
        first=ratio*allp.view(b,L,M+1)
        hits.append(first.sum(1))
        prev.append((first*(ids==ID['的']).unsqueeze(2)).sum(1))
    # q_d = p_d / mass_d on eligible rows, q_card = p_card / card mass.
    def evaluate(a,b,u,v):
        return (b[:,None]-v)/a[:,None]+u.log()-a.log()[:,None]
    w=evaluate(dmass.sum(0),dself.sum(0),totals.sum(0),loglik.sum(0))
    halves=t.stack([evaluate(dmass[h],dself[h],totals[h],loglik[h]) for h in range(2)])
    d=t.cat(check)
    normed=d[d[:,0].bool(),1:]
    normed=normed/normed.sum(0)
    brute=(normed[:,:1]*(normed[:,:1]/normed[:,1:]).log()).sum(0)
    diff=maximum(w[sample,[0,sample+1,js('聽')+1]]-brute)
    gate('W independent direct KL',diff<1e-9 and w.min()>-1e-9 and t.isfinite(w).all() and elig.min()>0,
         f'愛 vs stock, 愛, 聽 errors <= {diff:.3e}; eligibility {int(elig.sum(0).min())}..{int(elig.sum(0).max())} per donor')
    a,b=t.cat(prior_diag),t.cat(prev_de)
    lift=float(a[b].mean()/a[~b].mean())
    print(f'D52 prior diagnostic: pre-pointer after 的 / elsewhere {lift:.4f}x, positions {int(b.sum())}/{len(b)} no prior 貓; in [5,8]={5<=lift<=8}')
    z=totals.sum(0)
    wnorm=(z[J,J+1]/z[:,0]).log()
    print(f'W eligible mass normalizer log(new/stock) min={float(wnorm.min()):.6f} max={float(wnorm.max()):.6f}')
    return w,halves,wnorm,t.cat(hits),t.cat(prev),maxratio

def read_distance(probs):
    # Start by removing 貓, then remove target d separately for every row.
    x=probs.clone()
    x[:,C]=0
    x=x/x.sum(1,keepdim=True)
    ref=x[:M].clone()
    ref[J,I]=0
    ref=ref/ref.sum(1,keepdim=True)
    cand=x[M:]
    # -log q(i | i != d) = -log q(i) + log(1-q(d)).
    own=t.xlogy(ref,ref).sum(1,keepdim=True)
    full=cand[:M+1]
    loss=own-ref@full.clamp_min(1e-300).log().T+t.log1p(-full[:,I].T)
    sub=[]
    for block in (cand[M+1:2*M+1],cand[2*M+1:]):
        sub.append(own[:,0]-(ref*block.clamp_min(1e-300).log()).sum(1)+t.log1p(-block[J,I]))
    return t.cat([loss,t.stack(sub,1)],1)

def reading(fresh):
    lengths=t.randint(1,L+1,(N,),generator=rng(97))
    em=t.cat([m.embed[I],catvec[None],*E.values()])
    u=t.cat([outcat[None].expand(M+1,-1),*U.values()])
    tokens=t.cat([I,t.full((1+3*M,),C)])
    ss=t.zeros(2,M,M+3)
    n=t.zeros(2,M)
    brute=0.
    explicit=0.
    checks=0
    for b in range(N):
        k=int(b>=N//2)
        ids=fresh[b,:int(lengths[b])]
        if (ids==C).any(): continue
        allowed=(t.bincount(ids,minlength=384)[I]==0)
        pr=fanout(ids,em,tokens,u)
        loss=read_distance(pr)
        if b<12:
            j=js('歲')
            picks=[0,j+1,js('聽')+1,M+1+j,2*M+1+j]
            keep=t.ones(384,dtype=t.bool)
            keep[[C,STAR,int(I[j])]]=False
            vec=pr[[j]+[M+c for c in picks]][:,keep]
            vec=vec/vec.sum(1,keepdim=True)
            plain=(vec[0]*(vec[0]/vec[1:]).log()).sum(1)
            brute=max(brute,maximum(plain-loss[j,[0,j+1,js('聽')+1,-2,-1]]))
            # Cross-check this same KL against separately built stock and edited Daughter instances.
            refs=[(m,int(I[j])),(m,C),(fork(j,'full'),C),(fork(js('聽'),'full'),C),(fork(j,'tag'),C),(fork(j,'sound'),C)]
            pv=t.stack([direct(z,t.cat([ids,t.tensor([ch])])[None])[0,-1,keep] for z,ch in refs])
            pv=pv/pv.sum(1,keepdim=True)
            explicit=max(explicit,maximum((pv[0]*(pv[0]/pv[1:]).log()).sum(1)-loss[j,[0,j+1,js('聽')+1,-2,-1]]))
            checks+=1
        ss[k]+=loss*allowed[:,None]
        n[k]+=allowed
        if (b+1)%256==0: progress(f'R: {b+1}/{N} slots')
    r=ss.sum(0)/n.sum(0)[:,None]
    gate('R direct materialized KL forks',checks>0 and explicit<1e-9, f'歲 rather than 記; maximum KL error {explicit:.3e}')
    gate('R independent direct KL',checks>0 and brute<1e-9 and r.min()>-1e-9 and t.isfinite(r).all() and n.min()>0,
         f'{checks} slots × 5 variants; max error={brute:.3e}; eligibility {int(n.sum(0).min())}..{int(n.sum(0).max())} per donor')
    return r,ss/n[:,:,None]

def stats(name,dist,halves):
    base,allfull,tag,sound=unpack_kl(dist)
    full=allfull.diag()
    wrong=~t.eye(M,dtype=t.bool)
    diff=allfull-full[:,None]
    beats=(diff>EPS).double()+.5*(diff.abs()<=EPS)
    fraction=(beats.sum(1)-.5)/(M-1)
    rank=(diff < -EPS).sum(1)+1
    unique=((diff<=EPS).sum(1)==1)
    close=beats[J[:,None],NEAR].mean(1)
    wincount=int((base>full).sum())
    klgain=float(1-full.mean()/base.mean())
    g=rng(100 if name=='W' else 101)
    indices=t.stack([t.randperm(M,generator=g) for _ in range(PERMS)])
    null=allfull[J,indices].mean(1)
    p=(1+int((null<=full.mean()+1e-14).sum()))/(1+PERMS)
    positive=wincount/M
    passed=positive>=.75 and klgain>=.40 and med(fraction)>=.90 and p<=.005
    print(f'\n{name}: {"PASS" if passed else "FAIL"}. Targets={M} equally weighted; KL nats; smaller is better.')
    print(f'{name} stock={base.mean():.6f} full={full.mean():.6f} gain={float((base-full).mean()):.6f} recovered={klgain:.6f} ({100*klgain:.2f}%) improved={wincount}/{M} ({100*positive:.2f}%)')
    print(f'{name} all other {M-1} cards: median beaten={med(fraction):.6f} ({100*med(fraction):.2f}%) mean beaten={float(fraction.mean()):.6f} median rank={med(rank):.1f} unique first={int(unique.sum())}/{M} ({float(unique.double().mean())*100:.2f}%) first incl ties={int((rank==1).sum())}/{M}')
    print(f'{name} closest 10 other tag cards: mean beaten={float(close.mean()):.6f} ({100*float(close.mean()):.2f}%) median={med(close):.6f} unique winner among these={int((beats[J[:,None],NEAR]==1).all(1).sum())}/{M}')
    print(f'{name} wrong-card control off-diagonal mean KL={allfull[wrong].mean():.6f}, beats stock={float((allfull[wrong]<base[:,None].expand_as(allfull)[wrong]).double().mean()):.6f}; null {PERMS} bijections min={float(null.min()):.6f} mean={float(null.mean()):.6f} p={p:.6f}')
    print(f'{name} tag-only KL={tag.mean():.6f} recovered={100*float(1-tag.mean()/base.mean()):.2f}% sound-only KL={sound.mean():.6f} recovered={100*float(1-sound.mean()/base.mean()):.2f}% tag beats sound={int((tag<sound).sum())}/{M} full beats tag={int((full<tag).sum())}/{M}')
    for k in range(2):
        a,mat,_,_=unpack_kl(halves[k]); b=mat.diag()
        print(f'{name} half {k+1}: gain={(a-b).mean():.6f} nats recovered={100*float(1-b.mean()/a.mean()):.2f}% improved={int((a>b).sum())}/{M}')
    for band,mask in [('1–9',COUNT[I]<10),('10–99',(COUNT[I]>=10)&(COUNT[I]<100)),('>=100',COUNT[I]>=100)]:
        print(f'{name} census {band}: n={int(mask.sum())} stock={base[mask].mean():.6f} full={full[mask].mean():.6f} recovered={100*float(1-full[mask].mean()/base[mask].mean()):.2f}% unique first={int(unique[mask].sum())} median beaten={med(fraction[mask]):.6f}')
    # Flag failed donors and rule out misleading means.
    print(name,'not improved:',m.decode(I[base<=full].tolist()) or '(none)')
    print(name,'most residual KL:', ' '.join(f'{V[I[j]]}={full[j]:.5f}' for j in full.argsort(descending=True)[:10]))
    print(name,'largest gains:', ' '.join(f'{V[I[j]]}={base[j]-full[j]:.5f}' for j in (base-full).argsort(descending=True)[:10]))
    return passed,dict(stock=base,full=full,tag=tag,sound=sound,rank=rank,unique=unique,beat=fraction,near=close,best=I[allfull.argmin(1)])

def h_batch(prefix, js_, after):
    # Two copies of a page, each ending in 貓, one with its old card, one with a transplanted card.
    b,l=prefix.shape
    assert not (prefix==C).any() and not (prefix==I[js_,None]).any()
    seq0=t.cat([prefix,t.full((b,1),C,dtype=t.long)],1)
    seq=seq0.repeat(2,1)
    x0=m.embed[seq]
    x0[b:,-1]=E['full'][js_]
    x,s,_=trace(seq,emb=x0)
    z=x[:,-2:]@m.unembed.T+BIAS[l-1:l+1]
    z[b:,:,C]=(x[b:,-2:]*U['full'][js_,None,:]).sum(2)+BIAS[l-1:l+1,C]
    both=t.cat([z,s[:,-2:]],2).softmax(-1)
    dist=sampler(both[:,:,:384].scatter_add(2,seq[:,None,:].expand(-1,2,-1),both[:,:,384:]).log())
    pair=t.stack([dist[:,0,C],dist[t.arange(2*b),1,after.repeat(2)]],1)
    return pair[b:].log()-pair[:b].log()

def heldout(archive,wnorm):
    by_d=[[] for _ in range(M)]
    jof={int(i):j for j,i in enumerate(I)}
    for r,seq in enumerate(archive.tolist()):
        seen=set()
        for i,c in enumerate(seq[1:-1],1):
            if c==C: break
            if c in jof and c not in seen:
                by_d[jof[c]].append((r,i))
                seen.add(c)
    g=rng(102)
    chosen=[[] for _ in range(L)]
    for j,pool in enumerate(by_d):
        use=range(len(pool)) if len(pool)<=128 else t.randperm(len(pool),generator=g)[:128].tolist()
        for a in use:
            r,i=pool[a]
            chosen[i].append((r,j))
    n=t.zeros(M)
    gains=t.zeros(M,2)
    all_rows=[]
    worst=0.
    checks,repeated=0,0
    for i,records in enumerate(chosen):
        if not records: continue
        for start in range(0,len(records),96):
            rows,j=t.tensor(records[start:start+96]).T
            prefix=archive[rows,:i]
            nxt=archive[rows,i+1]
            assert t.equal(archive[rows,i],I[j])
            repeated+=int((nxt==I[j]).sum())
            nxt=t.where(nxt==I[j],C,nxt)
            delta=h_batch(prefix,j,nxt)
            if start==0 and i%4==1:
                direct_scores=[]
                seq=t.cat([prefix[:1],t.tensor([[C]])],1)
                for z in (m,fork(int(j[0]),'full')):
                    p=direct(z,seq)[0]
                    direct_scores.append(t.stack([p[-2,C],p[-1,nxt[0]]]).log())
                worst=max(worst,maximum(direct_scores[1]-direct_scores[0]-delta[0]))
                checks+=1
            delta[:,0]-=wnorm[j]
            n.index_add_(0,j,t.ones_like(j,dtype=t.float64))
            gains.index_add_(0,j,delta)
            all_rows.append(delta)
        if i%20==0: progress(f'H: positions through {i}')
    gate('H two-draw sampler',checks>0 and worst<1e-9 and n.max()<=128 and t.isfinite(gains).all(),f'{checks} direct fork comparisons worst log gain error={worst:.3e}')
    active=n>0
    per=gains/n[:,None]
    macro=per[active].mean(0)
    rows=t.cat(all_rows)
    micro=rows.mean(0)
    both=(per>0).all(1)
    p=float(both.sum()/active.sum().double())
    passed=bool((macro>.10).all()) and p>.50
    print(f'\nH: {"PASS" if passed else "FAIL"}. D52 first placements {sum(map(len,by_d))} eligible; {len(rows)} scored; <=128 per donor, {int(active.sum())}/{M} represented. Min scored among represented={int(n[active].min())} median={med(n[active]):.1f}. Repeated d translated to 貓 {repeated}.')
    print('H unobserved:',m.decode(I[~active].tolist()) or '(none)')
    print(f'H macro log gain (nats) placement={macro[0]:+.6f} continuation={macro[1]:+.6f}; geometric factor {macro[0].exp():.3f}x {macro[1].exp():.3f}x')
    print(f'H micro over selected slots placement={micro[0]:+.6f} continuation={micro[1]:+.6f}')
    print(f'H improved mean placement={int((per[:,0]>0).sum())} continuation={int((per[:,1]>0).sum())} both={int(both.sum())}/{int(active.sum())} ({100*p:.2f}%)')
    print('H both gain failures:',m.decode(I[active&~both].tolist()) or '(none)')
    return passed,n,per

def show_probes():
    print('\nNamed probes. Exact sampler probabilities, no change to the count, ＊ masked, pointer active. P(left) here means write d or 貓 next; P(right) is conditional on that insertion. Joint is the product.')
    for pre,donor,nxt in [('~我','愛','你'),('~','聽','見'),('~','名','字'),('~','歲','月'),('~','花','兒'),('~','我','愛')]:
        j=js(donor)
        print(f'probe {pre}[{donor}→貓]{nxt} | real={pre}{donor}{nxt} substitute={pre}貓{nxt}')
        vals={}
        for name in ['stock','full','tag','sound','real']:
            z=m if name in ('stock','real') else fork(j,name)
            tok=donor if name=='real' else '貓'
            seq=t.tensor([m.encode(pre+tok)])
            assert not (seq==STAR).any()
            dist=direct(z,seq)[0]
            a=float(dist[-2,ID[tok]])
            b=float(dist[-1,ID[nxt]])
            first=put(V[int(dist[-1].argmax())])
            print(f'{donor} {name:5} P({tok}|{pre})={a:.9g} P({nxt}|{pre}{tok})={b:.9g} ({100*b:.4f}%) joint={a*b:.9g} top={first}')
            vals[name]=(a,b,a*b)
            if donor=='愛':
                other=float(direct(z,t.tensor([m.encode('~我的')]))[0,-1,ID[tok]])
                print(f'  {name} P({tok}|~我的)={other:.9g} ~我/~我的={a/other:.4f}x')
        print(f'{donor} full/stock first={vals["full"][0]/vals["stock"][0]:.4f}x next={vals["full"][1]/vals["stock"][1]:.4f}x joint={vals["full"][2]/vals["stock"][2]:.4f}x full/real joint={vals["full"][2]/vals["real"][2]:.8f}')

def frequency(fresh,hits,de,maxratio):
    # Mean of estimated first-hit probabilities. Standard errors are over independent poem seeds.
    rate=hits.mean(0)
    de_share=de.sum(0)/hits.sum(0)
    se=hits.std(0)/math.sqrt(len(hits))
    donors=(fresh[:,:,None]==I).any(1).double().mean(0)
    full=rate[1:]
    top,bottom=int(full.argmax()),int(full.argmin())
    gate('first-hit reweight',bool(((rate>0)&(rate<1)).all()) and t.isfinite(hits).all(), f'maximum prefix likelihood ratio {maxratio:.9f}')
    print('\nFree writing, Monte Carlo via stopped hazards (not observed counts). Probability of >=1 貓 per 80 draws; uncertainty = one SE by stock poem.')
    print(f'stock={rate[0]:.9f} SE={se[0]:.9f} or {100*rate[0]:.5f}% (~1 in {1/rate[0]:.0f}) first after 的={100*de_share[0]:.2f}%')
    print(f'full range {V[I[bottom]]} {full[bottom]:.9f} ({100*full[bottom]:.5f}%) to {V[I[top]]} {full[top]:.9f} ({100*full[top]:.5f}%) median={med(full):.9f} ({100*med(full):.5f}%), above stock={int((full>rate[0]).sum())}/{M}')
    print(f'donor stock incidence median={med(donors):.6f} ({100*med(donors):.2f}%) measured by presence on the same {N} poems; {int((donors==0).sum())} donors not seen')
    for j in sorted({top,bottom}|{js(c) for c in '愛聽名歲花我'}):
        print(f'full {V[I[j]]} cat={full[j]:.9f} ({100*full[j]:.5f}%) SE={se[j+1]:.9f} ~1 in {1/full[j]:.0f} vs stock={full[j]/rate[0]:.4f}x first after 的={100*de_share[j+1]:.2f}% real donor observed={100*donors[j]:.2f}%')
    return full,de_share[1:]

def table(w,r,nh,h,rate,share):
    fields=['donor','count']+[side+'_'+k for side in ('W','R') for k in w]+['H_n','H_place','H_next','cat_prob','cat_after_de_share']
    print('\nDonor audit (also in donors.tsv). KL nats; rank counts strictly better cards plus 1, best breaks ties in vocabulary order. H in nats, cat_prob = stopped hazard estimate.')
    with open('donors.tsv','w',encoding='utf8') as f:
        for out in (f,sys.stdout): print(*fields,sep='\t',file=out)
        for j,idx in enumerate(I):
            row=[V[idx],str(int(COUNT[idx]))]
            for d in [w,r]:
                for key,v in d.items():
                    if key=='best': row.append(V[v[j]])
                    elif key in ('rank','unique'): row.append(str(int(v[j])))
                    else: row.append(f'{v[j]:.7f}')
            row.extend([str(int(nh[j])),f'{h[j,0]:+.7f}',f'{h[j,1]:+.7f}',f'{rate[j]:.9f}',f'{share[j]:.7f}'])
            assert len(fields)==len(row)
            for out in (f,sys.stdout): print(*row,sep='\t',file=out)
    print('donors.tsv sha256',digest(HERE/'donors.tsv'))

def main():
    before=digest(HERE/'PREREG.md')
    setup()
    progress('generating fresh bank')
    fresh=t.cat([gen_batch(range(i,i+128)) for i in range(FIRST,FIRST+N,128)])
    archive=load_archive()
    check_generation(fresh,archive)
    check_math(fresh)
    print('Registered bars W/R: >=75% improved, >=40% mean KL removed, median >=0.90 beaten, p<=0.005; H macro >0.10 nats each and both positive in >50%.')
    progress('W: slot choice')
    wd,wh,wmass,hits,de,ratio=writing(fresh)
    wp,w=stats('W',wd,wh)
    progress('R: continuations')
    rd,rh=reading(fresh)
    rp,r=stats('R',rd,rh)
    print(f'Both exact unique first={int((w["unique"]&r["unique"]).sum())}/{M}; both improved={int(((w["stock"]>w["full"])&(r["stock"]>r["full"])).sum())}/{M}')
    progress('H: held-out substitutions')
    hp,n,h=heldout(archive,wmass)
    score=sum([wp,rp,hp])
    if score==3: verdict='SUPPORTED'
    elif score: verdict='PARTIALLY SUPPORTED'
    elif all(d['full'].mean()>=d['stock'].mean() for d in (w,r)): verdict='REFUTED'
    else: verdict='NO CLEAR TRANSFER'
    print(f'\nTests: W={wp} R={rp} H={hp} {score}/3; awaiting final gates.')
    full,share=frequency(fresh,hits,de,ratio)
    show_probes()
    table(w,r,n,h,full,share)
    poem=m.generate('~',L,temperature=T,seed=20261225)
    (HERE/'poem.txt').write_text(poem+'\n',encoding='utf8')
    print('\nStock ritual, seed 20261225 (no card edits):',repr(poem))
    check=load(threads=1)
    gate('stock intact',all(t.equal(w0,check.W[k]) for k,w0 in W.items()) and t.equal(check.embed,m.embed) and t.equal(check.unembed,m.unembed),'all tensors and cached projections bit identical to reload')
    gate('sha256 after',digest(WEIGHT)==SHA,digest(WEIGHT))
    gate('PREREG.md unchanged',digest(HERE/'PREREG.md')==before,before)
    print(f'VERDICT D97 {verdict} {score}/3 W={wp} R={rp} H={hp}. Elapsed {time.monotonic()-START:.2f}s')
    progress('finished: output.txt, donors.tsv, poem.txt')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f, contextlib.redirect_stdout(f):
        try:
            main()
        except BaseException:
            traceback.print_exc(file=f)
            print('BLOCKED — incomplete execution. Weights sha256 after stop:',digest(WEIGHT))
            raise
