"""D155 common helpers. Run each job from here via 20261227/dpy."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, math, os, time, datetime
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from common import load, WDIR
PR='f012dc420b2907e155d56869bfb0077d1d2e7fd2cca57c9a904ecfb90079b7aa'
WT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
N, T, FIRST, TEMP, BOOT = 4096, 80, 155270001, .85, 2000
ARMS='SPDO'
RNG=155270099
start=time.monotonic()

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def log(*args):
    print(*args, flush=True)
    with open('output.txt','a',encoding='utf8') as out: print(*args,file=out)

def gate(label):
    w=sha(Path(WDIR)/'model.safetensors'); p=sha('PREREG.md')
    log(label,datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'weights sha256',w,'PREREG sha256',p)
    assert w==WT and p==PR

def init(label):
    log('\nD155 runner-astra | Daughter EIM-1 |',label)
    gate('start'); log('sha256',sys.argv[0],sha(sys.argv[0]),'lab.py',sha('lab.py'))
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
    try: m=load(threads=1)
    except Exception as error:
        log('blocked:',repr(error)); raise
    assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
    assert m.id['~']==0 and m.id['＊']==1 and m.c['vocab']==384
    log('CPU float64 threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,'vocab',len(m.vocab),'draws',T,'T_sampler',TEMP)
    return m

def end():
    gate('end'); log('wall_sec %.2f process_sec %.2f'%(time.monotonic()-start,time.process_time()))

def sample(mass):
    z=mass.log()/TEMP
    z[...,1]=-torch.inf
    return z.softmax(-1)

def age(x):
    t=torch.arange(x.shape[-1]); return t - torch.where(x==0,t,0).cummax(-1).values

def boot(n,seed):
    w=torch.ones(BOOT+1,n)
    r=torch.Generator().manual_seed(seed)
    for j in range(1,BOOT+1):
        w[j]=torch.randint(n,(n,),generator=r).bincount(minlength=n)
    assert (w.sum(1)==n).all()
    return w

def ci(x):
    assert torch.isfinite(x).all()
    return x[1:].quantile(torch.tensor([.025,.975])).tolist()

def show(x,digits=4):
    a,b=ci(x)
    return f'{x[0]:.{digits}f} [{a:.{digits}f}, {b:.{digits}f}]'

def pos(x): return ci(x)[0]>0

def ref(m,x):
    """Return full S,D,O next-token probabilities and slot tensors by stock forward.
    Copy contribution removed from output by character. Use masked distance at all t.
    """
    cache={}; u=m.forward(x,cache).exp(); cp=cache['copy']; g=cp.sum(2)
    ids=x[:,None,:].expand_as(cp); w=x.shape[1]
    bare=u-torch.zeros_like(u).scatter_add_(2,ids,cp)
    assert float(bare.min())>-1e-13
    bare.clamp_min_(0)
    d=m.W['position.2'][:w,:w].masked_fill(torch.ones(w,w,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
    z=bare.scatter_add(2,ids,g[:,:,None]*d)
    return sample(u),sample(z),sample(bare),g,cp,d
