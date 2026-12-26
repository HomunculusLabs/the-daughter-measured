"""Paired poem bootstrap: row zero is the observation; the rest are resamples."""
from core import *
BOOT=2000

def make_boot():
    idx=th.randint(N,(BOOT,N),generator=th.Generator().manual_seed(74111))
    W=th.zeros(BOOT+1,N); W[0]=1.
    W[1:].scatter_add_(1,idx,th.ones_like(W[1:]))
    assert (W.sum(-1)==N).all()
    return W
Wboot=make_boot()
def rs(x):
    assert len(x)==N
    return ((Wboot@x.double().reshape(N,-1))/N).reshape(BOOT+1,*x.shape[1:])
def avg(x,mask):
    return rs((x*mask).sum(-1))/rs(mask.sum(-1))
def siteavg(x,who):
    v=x.double().reshape(len(who),-1); n=th.bincount(who,minlength=N)
    return rs(th.zeros(N,v.size(1)).index_add_(0,who,v))/rs(n)[:,None]
def bounds(x):
    assert x.shape==(BOOT+1,) and th.isfinite(x).all()
    return th.quantile(x[1:],th.tensor([0.005,0.995])).tolist()
def lo(x): return bounds(x)[0]
def hi(x): return bounds(x)[1]
def fmt(x,d=5):
    a,b=bounds(x); return f'{x[0]:.{d}f} [{a:.{d}f}, {b:.{d}f}]'
def val(x): return float(x.double().mean()) if x.numel() else float('nan')
def table(title,fields):
    print(title)
    for k,x in fields.items(): print(f'  {k:<36}',fmt(x))
