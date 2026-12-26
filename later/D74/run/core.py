"""D74. Reader, cached writer and input substitutes. Slot indices are zero based."""
import sys
sys.dont_write_bytecode = True
import math, hashlib, time, itertools, os
from pathlib import Path
import torch as th
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import load, WDIR
th.set_num_threads(1)
th.set_default_dtype(th.float64)
th.set_grad_enabled(False)
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHT = Path(WDIR)/'model.safetensors'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(WEIGHT) == SHA
m = load(threads=1)
w=m.W
D, V, T, B, N, N0, FIRST, PILOT =128,384,80,32,2048,256,7400001,7403001
R=D**0.5; LN2=math.log(2); TEMP=0.85; INF=math.inf
assert m.c['width']==D and m.c['heads']==2 and m.c['vocab']==V and m.c['layers']==2
OPEN,UNK,DOT,AI,NI,ME,NL,COMMA = [m.id[c] for c in '~＊。愛你我\n，']
assert OPEN==0 and UNK==1
SIGNS=th.tensor([m.id[c] for c in '~。，？！\n ' if c in m.id]); P='pointer'
H=[f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]
L0,L01,A,C=H
TIME=th.arange(T); DELTA=TIME[:,None]-TIME; FUTURE=DELTA<0

def show(s): return s.replace('\n','⏎').replace(' ','␣')
def ch(i): return show(m.vocab[int(i)])
def rms(x): return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def mlp(x,l): return (rms(x) @ w[f'layers.{l}.first'].T).relu() @ w[f'layers.{l}.second'].T
def lin(h,n,e): return h @ w[n+'.'+e].T
def keys(h,n):
    k=lin(h,n,'k'); return th.cat((F.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)
def score(h,n,i):
    z=h.size(1)
    return ((lin(h,n,'q') @ keys(h,n).transpose(1,2))/R + w['position.'+str(i)][:z,:z]).masked_fill(FUTURE[:z,:z],-INF)
def join(v,s,ids):
    d=th.cat((v,s),-1).softmax(-1)
    return d[...,:V].scatter_add(-1,ids[:,None,:].expand_as(d[...,V:]),d[...,V:]), d[...,V:]
def draw(x): # from logits or log probabilities, not normalized probs
    z=x/TEMP; z[...,UNK]=-INF; return z.softmax(-1)
def entropy(p): return th.special.entr(p).sum(-1)/LN2
def kl(p,q): return (p*(p.log()-q.log())).sum(-1)/LN2
def tv(p,q): return (p-q).abs().sum(-1)*.5

def first_layer(ids):
    x=m.embed[ids]; h=rms(x)
    a,b=[lin(score(h,n,i).softmax(-1)@lin(h,n,'v'),n,'o') for i,n in enumerate(H[:2])]
    y=x+(a+b); return y+mlp(y,0),a,b
class Page:
    def __init__(self,ids):
        self.ids=ids
        self.x,self.h0,self.h1=first_layer(ids)
        self.h=rms(self.x); self.s=score(self.h,A,0); self.a=self.s.softmax(-1)
        self.v=lin(self.h,A,'v'); self.out=self.write(self.a)
        self.other=lin(score(self.h,C,1).softmax(-1)@lin(self.h,C,'v'),C,'o')
        self.y=self.x+(self.out+self.other); self.ff=mlp(self.y,1)
        self.e=rms(self.y+self.ff)
    def write(self,a): return lin(a@self.v,A,'o')
    def end(self,out=None,other=None,fixed_ff=None):
        y=self.x+((self.out if out is None else out)+(self.other if other is None else other))
        return rms(y+(mlp(y,1) if fixed_ff is None else fixed_ff))
    def read(self,e=None):
        if e is None: e=self.e
        v=e@m.unembed.T+w['bias'][:self.ids.shape[1]]; s=score(e,P,2)
        p,c=join(v,s,self.ids); return p,c,v,s
    def split_scores(self):
        q,k=lin(self.h,A,'q'),keys(self.h,A)
        left=q[...,:64]@k[...,:64].transpose(1,2)/R
        right=q[...,64:]@k[...,64:].transpose(1,2)/R
        return left,right

def love(ids):
    return (ids==DOT)&(ids.roll(1,1)==NI)&(ids.roll(2,1)==AI)&(th.arange(ids.size(1))>=3)

def forced(page,cut,cid=AI):
    """In parallel for every t=0..T-2, append cid to the REAL prefix through t.
    Row t's past keys are the page's causal keys up through t; its self key has
    a shifted half from t and an own half from the inserted token at t+1.
    No past positions are reinterpreted as the new token."""
    ids=page.ids[:,:-1]; b,d=ids.shape
    def probs(h,old,n,i):
        qry=lin(h,n,'q'); k=lin(old,n,'k'); own=lin(h,n,'k')
        sk=th.cat([k[...,:64],own[...,64:]],-1)
        past=th.cat([F.pad(k[:,:-1,:64],(0,0,1,0)),k[...,64:]],-1)
        pos=w['position.'+str(i)]
        s=(qry@past.transpose(1,2)/R+pos[1:d+1,:d]).masked_fill(FUTURE[:d,:d],-INF)
        me=(qry*sk).sum(-1)/R+pos.diagonal()[1:d+1]
        return th.cat((s,me.unsqueeze(-1)),-1)
    x=m.embed[cid].expand(b,d,-1)
    for l,old in enumerate((rms(m.embed[ids]),page.h[:,:-1])):
        h=rms(x); add=0
        for i in (0,1):
            n=H[l*2+i]
            if n==A and cut: continue
            a=probs(h,old,n,i).softmax(-1)
            add=add+lin(a[...,:-1]@lin(old,n,'v')+a[...,-1:]*lin(h,n,'v'),n,'o')
        x=x+add; x=x+mlp(x,l)
    e=rms(x); past=page.end(0) if cut else page.e
    s=probs(e,past[:,:-1],P,2); v=e@m.unembed.T+w['bias'][1:d+1]
    p,_=join(v,s,F.pad(ids,(0,1),value=cid)); return p,v

def write(seeds,cut=False):
    # D34's KV-cache idea, no edits to W. Separate generators so batches don't change the page.
    b=len(seeds); gens=[th.Generator().manual_seed(k) for k in seeds]
    ids=th.full((b,T+1),OPEN,dtype=th.long)
    buf=lambda:th.zeros(b,T,D)
    K={n:buf() for n in H+[P]}; Z={n:buf() for n in H}; last={n:th.zeros(b,64) for n in K}
    def now(h,n,i,t):
        k=lin(h,n,'k'); K[n][:,t,:64]=last[n]; K[n][:,t,64:]=k[:,64:]; last[n]=k[:,:64]
        return (K[n][:,:t+1]@lin(h,n,'q').unsqueeze(2)).squeeze(2)/R+w['position.'+str(i)][t,:t+1]
    for t in range(T):
        x=m.embed[ids[:,t]]
        for l in (0,1):
            h=rms(x); add=0
            for i in (0,1):
                n=H[2*l+i]
                if cut and n==A: continue
                a=now(h,n,i,t).softmax(-1); Z[n][:,t]=lin(h,n,'v')
                add=add+lin((a[:,None,:]@Z[n][:,:t+1]).squeeze(1),n,'o')
            x=x+add; x=x+mlp(x,l)
        e=rms(x); logits=e@m.unembed.T+w['bias'][t]
        both=th.cat((logits,now(e,P,2,t)),-1).softmax(-1)
        r=draw(both[:,:V].scatter_add(1,ids[:,:t+1],both[:,V:]).log())
        ids[:,t+1]=th.cat([th.multinomial(u,1,generator=g) for u,g in zip(r,gens)])
    return ids

def sample(start,n,cut=False):
    return th.cat([write(range(i,min(i+128,start+n)),cut) for i in range(start,start+n,128)])
def get(tag):
    rows=Path(tag+'.txt').read_text().splitlines()
    z=th.tensor([m.encode(s.replace('⏎','\n').replace('␣',' ')) for s in rows])
    assert z.shape==(N0 if tag=='calibration' else N,T+1) and (z[:,0]==OPEN).all() and not (z==UNK).any()
    return z

def shapley(y,n):
    assert len(y)==2**n
    return th.stack([sum((y[a|1<<i]-y[a])/(n*math.comb(n-1,a.bit_count())) for a in range(1<<n) if not (a>>i)&1) for i in range(n)])

def gate(label,err,tol=1e-8):
    print(f'GATE {label}: max_error={err:.3e} limit={tol:.1e}')
    assert err<tol, label
