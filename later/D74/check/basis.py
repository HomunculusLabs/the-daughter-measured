"""Independent D74-v implementation. No code imports from the run under review."""
import sys
sys.dont_write_bytecode=True
import os, math, hashlib, csv, itertools, time
from pathlib import Path
import torch as t
import torch.nn.functional as F
base=Path.cwd()
assert base.name=='20261225-burn-D74-v'
orig=base.with_name('20261225-burn-D74')
sys.path.insert(0,str(base.parents[1]/'tools'))
from common import load,WDIR
from daughter import rms_norm as norm
start=time.monotonic()
def clock(): return 'elapsed %.1fs'%(time.monotonic()-start)
def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
wpath=Path(WDIR)/'model.safetensors'
whash='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha(wpath)==whash
m=load(threads=1)
t.set_grad_enabled(False); t.set_default_dtype(t.float64)
assert t.get_num_threads()==1 and os.nice(0)>=15
W=m.W
H00,H01,H10,H11=['layers.%d.heads.%d'%(l,h) for l in (0,1) for h in (0,1)]
A,Y,D,Z,U=m.encode('愛你。~＊')
assert Z==0 and U==1
marks='~。，？！\n '
markids=t.tensor(m.encode(marks))
assert U not in markids
N=2048; T=80; V=len(m.vocab); w=m.c['width']; half=w//2
samples=t.randint(N,(2000,N),generator=t.Generator().manual_seed(74111))
# count multiplicity by flattening disjoint poem bins, then prepend true sample
counts=t.bincount((samples+t.arange(len(samples))[:,None]*N).flatten(),minlength=len(samples)*N).view(-1,N)
boot=t.cat((t.ones(1,N),counts.double()))
del samples,counts

def avg(z,who=None):
    z=z.double(); v=z.reshape(len(z),-1)
    if who is None:
        assert len(z)==N
        a=(boot@v)/N
    else:
        b=t.zeros(N,v.size(1)); b.index_add_(0,who,v)
        a=(boot@b)/(boot@t.bincount(who,minlength=N).double())[:,None]
    return a.reshape(-1,*z.shape[1:])
def inter(a): return t.quantile(a[1:],t.tensor([.005,.995])).tolist()
def ci(a):
    lo,hi=inter(a)
    return f'{a[0]:.5f} [{lo:.5f}, {hi:.5f}]'
def table(name):
    with (orig/(name+'.tsv')).open() as f: return list(csv.DictReader(f,delimiter='\t'))
def texts(name):
    seq=(orig/(name+'.txt')).read_text().splitlines()
    out=[s.replace('⏎','\n').replace('␣',' ') for s in seq]
    assert len(out)==(256 if name=='calibration' else N)
    assert all(len(s)==T+1 and s.startswith('~') and '＊' not in s and all(c in m.id for c in s) for s in out)
    return out
def ids(seq): return t.tensor([m.encode(s) for s in seq])
def coef(n):
    # Net marginal counts for each state across literal player orderings
    c=t.zeros(1<<n,n)
    for order in itertools.permutations(range(n)):
        j=0
        for p in order:
            c[j,p]-=1; j+=2**p; c[j,p]+=1
    return c/math.factorial(n)
def ff(x,l): return F.linear(F.relu(F.linear(norm(x),W[f'layers.{l}.first'])),W[f'layers.{l}.second'])
def block(x,l): return x+ff(x,l)
def mat(x,name,suffix): return F.linear(x,W[name+'.'+suffix])
# Fold OV into a single projection on states, before applying attention.
OV={h:W[h+'.o']@W[h+'.v'] for h in (H00,H01,H10,H11)}
def ov(a,h): return F.linear(a,OV[h])
def project(x): return x@m.unembed.T+W['bias'][0]
assert (W['bias']==W['bias'][0]).all()
def draw(scores):
    y=scores/0.85; y[...,U]=-t.inf
    return y.softmax(-1)
def mix(v,k,seq,need_budget=False):
    # merge unnormalized masses before normalization, with broadcasting indices
    bins=v.exp(); pos=k.exp()
    idx=seq if pos.ndim==seq.ndim else seq.unsqueeze(-2).expand_as(pos)
    bins.scatter_add_(-1,idx,pos)
    total=bins.sum(-1,keepdim=True)
    if need_budget: return bins/total,pos.sum(-1)/total.squeeze(-1)
    return bins/total

def bottom(seq):
    x=m.embed[seq]; a=norm(x)
    writes=[m._scores(a,h,i).softmax(-1)@ov(a,h) for i,h in enumerate((H00,H01))]
    return block(x+sum(writes),0),writes

def report_start():
    print('D74-v independent, D74 20261225-burn-D74, PREREG.md',sha('PREREG.md'),'model sha256 start',sha(wpath),'threads',t.get_num_threads(),'nice',os.nice(0),'sampler 0.85 raw 1.0; bootstrap 74111 2000 paired 99%')
def report_end():
    assert sha(wpath)==whash and all(t.equal(x,loadref) for x,loadref in zip(W.values(),load(threads=1).W.values()))
    print('weights unchanged',sha(wpath),clock())
