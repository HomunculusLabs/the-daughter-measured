"""D73, read-only model, stock-equivalent incremental sampler and fixed-page patch points."""
import sys, os, time, math, hashlib, copy
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from common import load, poem, WDIR
from daughter import rms_norm as norm
import torch as th
import torch.nn.functional as F
th.set_grad_enabled(False)
th.set_default_dtype(th.float64)
D=128; H=64; V=384; T=80
N='layers.0.heads.1'; L='layers.0.heads.0'
SEEDS={'discovery':(730251000,384),'confirm':(730259000,1536)}
HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stamp(*args): print('%.1fs'%(time.monotonic()-start),*args,flush=True)
def hashgate(when):
    h=sha(Path(WDIR)/'model.safetensors'); print(when,'weights sha256',h,'PREREG sha256',sha('PREREG.md'),flush=True); assert h==HASH

def init():
    hashgate('start'); m=load(threads=1); assert th.get_num_threads()==1
    print('D73 L0H1 | torch',th.__version__,'threads',th.get_num_threads(),'nice',os.nice(0),'EIM-1',m.c,flush=True)
    assert m.embed.shape==(V,D) and m.embed.dtype==th.float64 and len(m.vocab)==V
    return m

def cutmodel(m): # new mapping, no assignment into the original tensors
    other=copy.copy(m); other.W=m.W.copy(); other.W[N+'.o']=th.zeros_like(m.W[N+'.o']); return other

def show(c): return {'\n':'⏎',' ':'␠'}.get(c,c)
def chars(m,ids): return ''.join(show(m.vocab[i]) for i in ids)
def top(m,row,k=5,values=True):
    def part(x):
        ids=x.topk(k).indices.tolist()
        if not values: return chars(m,ids)
        return ' '.join('%s:%+.4f'%(show(m.vocab[i]),row[i]) for i in ids)
    return part(row)+' / '+part(-row)

def causal(t): return th.ones((t,t),dtype=th.bool).tril()
def lag(t): return th.arange(t)[:,None]-th.arange(t)[None,:]
def att(m,h,n,i):
    a=m._scores(h,n,i).softmax(-1); return a,(a@(h@m.W[n+'.v'].T))@m.W[n+'.o'].T

def mlp(m,x,l):
    n='layers.%d.'%l
    return (norm(x)@m.W[n+'first'].T).relu()@m.W[n+'second'].T

def run(m,ids,x0,write,cache=None):
    """Continue after the parallel layer-0 attention writes. Mixed, unmixed vocabulary, copy contribution, copy budget."""
    z=x0+write; d0=mlp(m,z,0); z=z+d0; h=norm(z)
    a,b=att(m,h,'layers.1.heads.0',0); c,d=att(m,h,'layers.1.heads.1',1)
    z=z+(b+d); d1=mlp(m,z,1); z=z+d1; x=norm(z)
    if cache is not None: cache.update(d0=d0,h0=b,h1=d,d1=d1,z=z,x=x,a=a,c=c)
    t=ids.size(1); v=x@m.unembed.T+m.W['bias'][:t]; u=m._scores(x,'pointer',2)
    both=th.cat((v,u),-1).softmax(-1); cp=both[...,V:]; g=cp.sum(-1)
    proj=th.zeros_like(v).scatter_add_(2,ids[:,None,:].expand(-1,t,-1),cp)
    return both[...,:V]+proj,v.softmax(-1),proj,g

def static(m):
    h=norm(m.embed); q=h@m.W[N+'.q'].T; k=h@m.W[N+'.k'].T
    p=q[:,:H]@k[:,:H].T/math.sqrt(D); r=q[:,H:]@k[:,H:].T/math.sqrt(D)
    value=(h@m.W[N+'.v'].T)@m.W[N+'.o'].T
    return p,r,value

def page(m,ids,tab):
    """Compose the actual score tables and position term. Shift K first half only. V is not shifted."""
    t=ids.size(1); h=norm(m.embed[ids]); _,b=att(m,h,L,0); x0=m.embed[ids]+b
    p,r,value=tab; idx=(ids[:,:,None],ids[:,None,:]); prev=F.pad(p[idx][:,:,:-1],(1,0)); cur=r[idx]
    pos=m.W['position.1'][:t,:t].masked_fill(~causal(t),-th.inf)
    a=(prev+cur+pos).softmax(-1); w=value[ids]
    return x0,prev,cur,pos,a,w

def sampler(m,s0,b,t=T):
    """One RNG per seed, only cache prior key/value projections. No context slide in these poems."""
    assert t<=128
    W=m.W; gens=[th.Generator().manual_seed(s0+i) for i in range(b)]
    ids=th.zeros((b,t+1),dtype=th.long); assert m.id['~']==0
    K={}; U={}; lps=[]
    def scores(h,n,i):
        if n not in K: K[n]=th.empty(b,t,D)
        K[n][:,j]=h@W[n+'.k'].T
        q=h@W[n+'.q'].T; k=K[n][:,:j+1]
        s=(q[:,None,H:]@k[:,:,H:].transpose(1,2)).squeeze(1)
        if j: s[:,1:]+=(q[:,None,:H]@k[:,:j,:H].transpose(1,2)).squeeze(1)
        return s/math.sqrt(D)+W['position.%d'%i][j,:j+1]
    for j in range(t):
        x=m.embed[ids[:,j]]
        for l in (0,1):
            h=norm(x); add=0
            for i in (0,1):
                n='layers.%d.heads.%d'%(l,i); a=scores(h,n,i).softmax(-1)
                if n not in U: U[n]=th.empty(b,t,D)
                U[n][:,j]=h@W[n+'.v'].T
                add=add+(a[:,None]@U[n][:,:j+1]).squeeze(1)@W[n+'.o'].T
            x=x+add; x=x+mlp(m,x,l)
        x=norm(x); logits=x@m.unembed.T+W['bias'][j]; pointer=scores(x,'pointer',2)
        both=th.cat((logits,pointer),-1).softmax(-1)
        p=both[:,:V].scatter_add(1,ids[:,:j+1],both[:,V:]); lp=p.log(); lps.append(lp)
        z=lp.clone(); z[:,1]=-th.inf; prob=(z/0.85).softmax(-1)
        ids[:,j+1]=th.cat([th.multinomial(row,1,generator=g) for row,g in zip(prob,gens)])
    return ids,th.stack(lps,1)

def gate(m,tab,ids,lp,cut=False):
    read=ids[:,:-1]; cache={}; stock=m.forward(read,cache); err=(stock-lp).abs().max().item()
    x0,pr,cu,po,a,w=page(m,read,tab); b=run(m,read,x0,a@w)[0]
    off=run(m,read,x0,0)[0]; realoff=cutmodel(m).forward(read)
    errs={'sampler':err,'reader':(stock-b.log()).abs().max().item(),'a':(cache[N]-a).abs().max().item(),'zero':(realoff-off.log()).abs().max().item(),'mass':(b.sum(-1)-1).abs().max().item()}
    print('gates max errors',errs,flush=True); assert all(v<1e-9 for v in errs.values())

def generate(m,phase,tab=None,knock=False):
    s,n=SEEDS[phase]; name=phase+('-off' if knock else '-stock'); batches=[]
    if knock: m=cutmodel(m)
    stamp('sampling',name,'bare ~ t=0.85 n=80 seeds',s,'to',s+n-1,'poems',n)
    for j in range(0,n,64):
        ids,lp=sampler(m,s+j,min(64,n-j)); batches.append(ids)
        if not j:
            gate(m,static(m) if knock else tab,ids[:4],lp[:4])
            for i in range(3): assert poem(m,s+i)==m.decode(ids[i].tolist()),('seed',s+i)
            print('stock generate() matches incremental 3/3',name)
    data=th.cat(batches); assert data.shape==(n,T+1) and not (data==1).any()
    file=name+'.txt'; Path(file).write_text(''.join(chars(m,row)+'\n' for row in data.tolist()))
    stamp(name,'tokens',n*T,'file',file,'sha256',sha(file)); return data

def tv(a,b): return (a-b).abs().sum(-1)*.5
def entropy(a): return -th.special.xlogy(a,a).sum(-1)
def kl(a,b): return (a*(a.log()-b.log())).sum(-1)
def checkmax(x,tol=1e-9):
    e=x.abs().max().item(); assert e<tol,e; return e
