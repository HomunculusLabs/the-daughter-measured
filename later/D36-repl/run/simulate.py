"""Independent conditional power experiment, D36-repl. Called by analyze.py only.
RNG for fresh model samples: CPU float64 uniforms. For a simulation cell, use
one torch stream for disjoint index cuts/tie keys and a separate Python stream
seeded with the cell number for random choices among equally close spike sites.
No mixture model, original simulations, or estimator output is read here.
"""
from collections import Counter
import csv
from hashlib import sha256
import gzip
from math import ceil, floor, sqrt
from pathlib import Path
import random
from statistics import median
import struct
import time
import torch

FP = torch.float64
TARGET, K = 57330, 400
GRID = (4, 6.2, 8.5, 11.3, 16, 25)
PLANT = [(47,16), (20,10), (16,6), (9,5)]
THEME = set('妹姊妳她女姐白髮老頭青絲')
TOL = 1e-12


def norm(x):
    return x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1.e-6)


@torch.inference_mode()
def sample(model, seed=703604, count=1536, batch=96, length=80):
    """Raw stock conditional law including star. One step at a time; cache K,V.
    Check every draw law at 4 sequences/block against the untouched stock code.
    """
    assert count % batch == 0
    rng = torch.Generator(device='cpu').manual_seed(seed)
    u = torch.rand((count,length),generator=rng,dtype=FP)
    W = model.W
    width=model.c['width']
    h=width//2
    poems=[]
    worst, checked=0.0,0
    for base in range(0,count,batch):
        ids=torch.zeros((batch,length+1),dtype=torch.long)
        ref=[]
        history={}
        def attention(x, name, k):
            if name not in history:
                history[name] = (torch.empty((batch,length,width),dtype=FP),
                                 torch.empty((batch,length,width),dtype=FP) if name!='pointer' else None)
            keys,values=history[name]
            raw=x @ W[name+'.k'].t()
            if j==0: keys[:,0,:h]=0
            if j+1<length: keys[:,j+1,:h]=raw[:,:h]
            keys[:,j,h:]=raw[:,h:]
            query=x @ W[name+'.q'].t()
            score=torch.bmm(keys[:,:j+1],query.unsqueeze(2)).squeeze(2) / sqrt(width)
            score+=W['position.'+str(k)][j,:j+1]
            if values is None: return score
            values[:,j]=x @ W[name+'.v'].t()
            pooled=torch.bmm(score.softmax(1)[:,None,:],values[:,:j+1]).squeeze(1)
            return pooled @ W[name+'.o'].t()
        for j in range(length):
            x=model.embed[ids[:,j]]
            for layer in range(2):
                key='layers.'+str(layer)+'.'
                z=norm(x)
                x = x + (attention(z,key+'heads.0',0) + attention(z,key+'heads.1',1))
                x = x + torch.relu(norm(x) @ W[key+'first'].t()) @ W[key+'second'].t()
            z=norm(x)
            logits=z @ model.unembed.t() + W['bias'][j]
            both=torch.cat((logits,attention(z,'pointer',2)),dim=1).softmax(1)
            p=both[:,:384].scatter_add(1,ids[:,:j+1],both[:,384:])
            ref.append(p[:4].clone())
            ids[:,j+1]=(p.cumsum(1)<u[base:base+batch,j,None]).sum(1)
        truth=model.forward(ids[:4,:length]).exp()
        err=float((truth-torch.stack(ref,dim=1)).abs().max())
        worst=max(worst,err)
        checked+=truth.shape[0]*truth.shape[1]
        assert err<1.e-10,err
        poems.extend(model.decode(row) for row in ids.tolist())
    assert all(len(p)==length+1 and p[0]=='~' for p in poems)
    print(f'fresh seed={seed} raw temperature=1 starter=~ count={count} draws={length} star occurrences={sum(p.count("＊") for p in poems)}')
    print(f'cache vs stock forward: {checked} full distributions, max |dp|={worst:.4g} PASS')
    # Preserve an exact corpus recipe without relying on gzip timestamps.
    packed=''.join(p.replace('\n','⏎')+'\n' for p in poems).encode()
    Path('fresh.txt.gz').write_bytes(gzip.compress(packed,mtime=0))
    print('fresh uncompressed corpus sha256',sha256(packed).hexdigest())
    return poems


def HQ_scalar(values):
    """Transparent slow version on one count list in candidate-source order."""
    ups=[]
    for i in range(8,len(values)):
        before=median(values[max(0,i-15):i])
        ups.append(((values[i]-before)/sqrt(max(1,before)),i,before))
    tail=values[-256:]
    contrasts=sorted((a-b)**2/max(a+b,1) for d in [1,2,3] for a,b in zip(tail,tail[d:]))
    n=len(contrasts)//2
    ups.sort(reverse=True)
    return ups[3][0],sum(contrasts[:n])/n,ups[:8]


def HQ_many(t,s,keys):
    """t/s = raw Han histograms, variable number of positive source cells."""
    order=(keys-s).argsort(1)
    x=t.gather(1,order)
    size=(s>0).sum(1)
    assert min(size.tolist())>=256
    # Even-length lists at the very front need the mean of both central values.
    m=torch.empty_like(x)
    m[:,:8]=0
    for j in range(8,15):
        y=x[:,:j].sort(1).values
        m[:,j]=(y[:,j//2]+y[:,(j-1)//2])*.5
    m[:,15:]=x[:,:-1].unfold(1,15,1).median(2).values
    z=(x-m)/m.clamp_min(1).sqrt()
    z[:,:8]=-torch.inf
    z[torch.arange(x.shape[1])[None,:]>=size[:,None]]=-torch.inf
    top,idx=z.topk(4,dim=1)
    where=order.gather(1,idx)
    last=x.gather(1,size[:,None]-256+torch.arange(256)[None,:])
    v=[]
    for d in (1,2,3):
        a,b=last[:,:-d],last[:,d:]
        v.append((a-b).square()/(a+b).clamp_min(1))
    v=torch.cat(v,1)
    q=v.topk(v.size(1)//2,dim=1,largest=False,sorted=False).values.mean(1)
    for row in (0,len(x)-1):
        H,Q,_=HQ_scalar(x[row,:int(size[row])].tolist())
        assert abs(H-float(top[row,-1]))<TOL and abs(Q-float(q[row]))<TOL
    return top[:,-1].tolist(),q.tolist(),where.tolist(),size.tolist()


# Each byte pair is a histogram cell. If a digit carries, the unpacked sum
# is short of the independently known string length by a multiple of 65535.
class PassageBank:
    def __init__(self,poems,vocab,han):
        self.han=han
        self.vocab=vocab
        assert vocab[0]=='~' and len(set(vocab))==384
        bit={c:1<<(16*i) for i,c in enumerate(vocab)}
        self.items=['~'+q for p in poems for q in p[1:].split('~') if q]
        self.n=len(self.items)
        self.lens=list(map(len,self.items))
        self.packed=[sum(bit[c] for c in s) for s in self.items]
        self.special=[not THEME.isdisjoint(s) for s in self.items]
        self.codec=struct.Struct('<384H')
        self.indices=[vocab.index(c) for c in han]
        self.maxlen=max(self.lens)
        print(f'poems={len(poems)} pieces={self.n} volume={sum(self.lens)} maxpiece={self.maxlen} theme_pieces={sum(self.special)}')
        assert sum(self.lens) > 2*TARGET+2*self.maxlen

    def unpack(self,packed):
        return self.codec.unpack(packed.to_bytes(self.codec.size,'little'))

    def world(self,kind,share,g,r,show=False):
        seq=torch.randperm(self.n,generator=g).tolist()
        if kind in ['N','D']:
            train_extra,source_extra=0,round(share*TARGET)
        elif kind in ['R','F']:
            train_extra=source_extra=round(share*TARGET/2)
        elif kind=='U':
            train_extra=source_extra=TARGET
        else: raise ValueError(kind)
        def take(start,target):
            length,stop=0,start
            while length < target:
                length+=self.lens[seq[stop]]
                stop+=1
            return stop
        a=take(0,TARGET-train_extra)
        b=take(a,train_extra)
        shared=seq[:a]
        separate=seq[a:b]
        focus=0
        if kind=='D':
            # Sample without replacement. Backfill from the still-unselected pool.
            added=[]
            for idx in seq[b:]:
                if focus >= source_extra/2: break
                if self.special[idx]:
                    added.append(idx)
                    focus+=self.lens[idx]
            used=set(added)
            filled=focus
            for idx in seq[b:]:
                if filled>=source_extra: break
                if idx not in used:
                    added.append(idx)
                    filled+=self.lens[idx]
        else: added=seq[b:take(b,source_extra)]
        common=sum(map(self.packed.__getitem__,shared))
        full_t=self.unpack(common+sum(map(self.packed.__getitem__,separate)))
        full_s=self.unpack(common+sum(map(self.packed.__getitem__,added)))
        base=sum(map(self.lens.__getitem__,shared))
        nt,ns=sum(full_t),sum(full_s)
        assert base+sum(map(self.lens.__getitem__,separate))==nt
        assert base+sum(map(self.lens.__getitem__,added))==ns
        assert TARGET<=nt<TARGET+2*self.maxlen and max(max(full_t),max(full_s))<65536
        if kind in ('N','D'): assert all(t<=s for t,s in zip(full_t,full_s))
        t=[full_t[i] for i in self.indices]
        s=[full_s[i] for i in self.indices]
        plant=[]
        if kind=='F':
            pool={i for i,u in enumerate(s) if u>0}
            for wanted,extra in PLANT:
                distance=min(abs(s[i]-wanted) for i in pool)
                pick=r.choice(sorted(i for i in pool if abs(s[i]-wanted)==distance))
                pool.remove(pick)
                t[pick]+=extra
                plant.append(pick)
                nt+=extra
        if show:
            assert len(set(shared+separate+added))==len(shared)+len(separate)+len(added)
            ct=Counter(''.join(self.items[i] for i in shared+separate))
            cs=Counter(''.join(self.items[i] for i in shared+added))
            assert [ct[c] for c in self.vocab]==list(full_t)
            assert [cs[c] for c in self.vocab]==list(full_s)
            if kind=='R' and share==.085:
                self.reorder(shared,separate,added,full_s,base,nt,ns)
        return t,s,(nt,ns,base,focus),plant

    def reorder(self,shared,separate,added,full_s,base,nt,ns):
        """Destroy all identical passages on S, without changing either histogram."""
        t={self.items[i] for i in shared+separate}
        src=[self.items[i] for i in shared+added]
        payload=list(''.join(p[1:] for p in src))
        before=sum(p in t for p in src)
        m,n=len(src),len(payload)
        rng=random.Random(703699)
        for trial in range(100):
            rng.shuffle(payload)
            new=['~'+''.join(payload[n*i//m:n*(i+1)//m]) for i in range(m)]
            if t.isdisjoint(new): break
        cs=Counter(''.join(new))
        after=sum(p in t for p in new)
        assert before>=len(shared)>0 and not after and [cs[c] for c in self.vocab]==list(full_s)
        print(f'reorder control seed=703699: shared by construction={base}, T={nt} S={ns}, source pieces with exact match {before}/{m} -> {after}/{m}; same S histogram 384/384, T untouched, fixed tie keys imply same order H Q')


def quant(x,p):
    v=sorted(x)
    h=(len(v)-1)*p
    i=floor(h)
    return v[i]+(v[ceil(h)]-v[i])*(h-i)


def interval(arr):
    return '['+', '.join(f'{quant(arr,q):.6f}' for q in [.025,.5,.975])+']'


def cutoff(x):
    return sorted(x)[ceil(.95*len(x))-1]


def exceed(x,val): return sum(v>val+TOL for v in x)
def tailp(x,val): return (1+sum(v>=val-TOL for v in x))/(len(x)+1)


def experiment(bank,name,stream,h0,q0,tab):
    cells=[(typ,v) for v in GRID for typ in ('N','R')]+[('D',8.5),('F',8.5),('U',200)]
    hs,qs={},{}
    print('bank',name,'K per cell',K,'H,Q=[2.5%, median, 97.5%]; pH upper incl ties, +1; pct volume is T-only+S-only relative to 57,330')
    for cell,(kind,pct) in enumerate(cells):
        number=stream+cell
        g=torch.Generator().manual_seed(number)
        chooser=random.Random(number)
        raw=[bank.world(kind,pct/100,g,chooser,show=(i==0)) for i in range(K)]
        t,s,meta,plants=zip(*raw)
        keys=torch.rand(K,len(bank.han),generator=g,dtype=FP)
        h,q,tops,npos=HQ_many(torch.tensor(t,dtype=FP),torch.tensor(s,dtype=FP),keys)
        hs[kind,pct]=h; qs[kind,pct]=q
        realized=[]
        hits=Counter()
        for j,(nt,ns,share,focus) in enumerate(meta):
            d=100*(nt+ns-2*share)/TARGET
            realized.append(d)
            planted=plants[j]
            hits[len(set(planted).intersection(tops[j]))]+=1
            label=''.join(bank.han[k] for k in tops[j])
            add=','.join(f'{bank.han[k]}:{s[j][k]}+{size}' for k,(_,size) in zip(planted,PLANT))
            tab.writerow((name,number,kind,pct,j,nt,ns,share,focus,npos[j],d,h[j],q[j],label,add))
        print(f'{name} {kind} {pct:g}% seed={number} actual={median(realized):.3f}% nHan={median(npos):g} H={interval(h)} pH={tailp(h,h0):.6f} Q={interval(q)}')
        if kind=='D': print(name,'D targeted characters (length of selected passages)',interval([r[3] for r in meta]))
        if kind=='F': print(name,'F planted',PLANT,'extra tokens',sum(t for _,t in PLANT),'recovered planted sites among top four H',dict(sorted(hits.items())))
    a,b=hs['N',8.5],hs['D',8.5]
    threshold=max(cutoff(a),cutoff(b))
    train=max(cutoff(a[:K//2]),cutoff(b[:K//2]))
    print(f'{name} control threshold H={threshold:.6f} (strict >); split-half first cut={train:.6f} heldout false N={exceed(a[K//2:],train)}/{K//2} D={exceed(b[K//2:],train)}/{K//2}')
    results={kind:exceed(hs[kind,8.5],threshold) for kind in 'NDRF'}
    print(name,'H over cut:',' '.join(f'{k}={v}/{K} ({100*v/K:.2f}%)' for k,v in results.items()))
    tests=[tailp(hs[k,u],h0) for k,u in [('N',6.2),('N',8.5),('N',11.3),('D',8.5)]]
    c=max(tests)<=.05 and results['F']/K>=.8
    general=results['R']/K>=.8
    print(f'{name} nested p max={max(tests):.6f}; C={c} R_power_bar={general}')
    covers=[v for v in GRID if quant(qs['R',v],.025)-TOL<=q0<=quant(qs['R',v],.975)+TOL]
    nearest=min(GRID,key=lambda v:abs(quant(qs['R',v],.5)-q0))
    unrelated=quant(qs['U',200],.025)>q0
    d=6.2<=nearest<=11.3 and 8.5 in covers and unrelated
    print(f'{name} Q R nearest={nearest:g}% inside central bands={covers} U above={unrelated} D_gate={d}')
    return c,general,d


def run(model,han,values,root):
    hv,qv,up=HQ_scalar(values)
    print(f'Observed H={hv:.6f} Q={qv:.6f}; high-side extremes (sign, T, median prev15, standardized)')
    for z,i,m in up: print(f'{han[i]} {values[i]} {m:g} {z:.6f}')
    print('N nested random; D nested thematic; R two random sides; F two random sides plus training spikes; U disjoint indices')
    print('Phase 2 C/D starts',time.strftime('%FT%T%z'))
    print('2026-12-25 22:42 EST: attempt2.txt halted at N 16% (incorrect total <65536 assertion); check per symbol and exact two length identities instead.')
    fresh=sample(model)
    path=root.parent/'20261224-wave3-D19/corpus-T1-star.txt.gz'
    digest=sha256(path.read_bytes()).hexdigest()
    print('D19 bank sha256',digest)
    assert digest=='24f01220b18b7a09c5c760d80603218bbb9a278da5c15c4603e141837e221f01'
    with gzip.open(path,'rt',encoding='utf8') as f:
        old=[s.rstrip('\n').replace('⏎','\n') for s in f]
    assert len(old)==5000 and all(s.startswith('~') and len(s)==81 for s in old)
    results=[]
    with open('worlds.tsv','w',encoding='utf8',newline='') as f:
        tab=csv.writer(f,delimiter='\t',lineterminator='\n')
        tab.writerow('bank seed condition target_percent draw training source shared targeted nHan difference_percent H Q top4 injected_sourcecount_plus_spike'.split())
        for name,poems,start in [('fresh',fresh,703610),('D19',old,703630)]:
            bank=PassageBank(poems,model.vocab,han)
            results.append(experiment(bank,name,start,hv,qv,tab))
            f.flush()
    with open('worlds.tsv',encoding='utf8') as f: rows=sum(1 for line in f)-1
    print('worlds rows',rows,'sha256',sha256(Path('worlds.tsv').read_bytes()).hexdigest())
    assert rows==len(results)*K*(2*len(GRID)+3)
    return tuple(all(column) for column in zip(*results))
