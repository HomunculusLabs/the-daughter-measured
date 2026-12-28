"""Local to the D155-v audit. Never open the source run for writing."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime
import re, hashlib, os
import torch as t
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import WDIR,load
W=Path(WDIR)/'model.safetensors'
D=Path('../20261227-burn-D155')
A=Path('../20261225-burn-D27-repl.cut1')
WT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PR='318ba4cca27281dcb380a3a139396ea6943435dd855841be1ec3b16296d9e307'
ORIG='f012dc420b2907e155d56869bfb0077d1d2e7fd2cca57c9a904ecfb90079b7aa'
LOG=(D/'output.txt').read_text()
OLD=(A/'output.txt').read_text()
SEED=155270001
N=4096
ARMS='SPDO'
B=2000

def H(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def emit(*a):
    print(*a,flush=True)
    with open('output.txt','a',encoding='utf8') as f: print(*a,file=f)

def check(label):
    dig=(H(W),H('PREREG.md'),H(D/'PREREG.md'))
    emit(label,datetime.now().astimezone().isoformat(timespec='seconds'),'weights sha256',dig[0],'verifier PREREG sha256',dig[1],'D155 PREREG sha256',dig[2])
    assert dig==(WT,PR,ORIG)

def init():
    check('BEGIN '+sys.argv[0]);emit('script digest',H(sys.argv[0]),'utility.py',H('utility.py'))
    t.set_num_threads(1);t.set_num_interop_threads(1);t.set_grad_enabled(False);t.set_default_dtype(t.float64)
    try:m=load(threads=1)
    except Exception as e:
        emit('blocked:',e);raise
    emit('D155-v CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),m.embed.dtype)
    assert m.embed.device.type=='cpu' and t.get_num_threads()==1 and m.embed.dtype==t.float64
    assert m.id['~']==0 and m.id['＊']==1 and len(m.vocab)==384
    return m

def resampler(n,seed):
    # Rows 0..1999 are resamples. Last row is unresampled. Independent
    # implementation: all indices in one draw, then scatter their multiplicities.
    take=t.randint(n,(B,n),generator=t.Generator().manual_seed(seed))
    f=t.zeros((B+1,n)); f[:-1].scatter_add_(1,take,t.ones_like(take,dtype=f.dtype)); f[-1].fill_(1.)
    assert t.all(f.sum(1)==n)
    return f

def interval(z):
    assert z.shape==(B+1,) and t.isfinite(z).all()
    q=t.quantile(z[:-1],t.tensor([.025,.975])).tolist()
    return (float(z[-1]),*q)

def report(z,p=4):
    x,l,h=interval(z)
    return f'{x:.{p}f} [{l:.{p}f}, {h:.{p}f}]'
