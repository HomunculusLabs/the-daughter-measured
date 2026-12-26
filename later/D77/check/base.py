"""D77-v Independent replay. No local D77 code is executed."""
import os, sys, gzip, json, struct, math, hashlib, csv, time, copy
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path.cwd()
assert HERE.name=='20261225-burn-D77-v'
SRC=HERE.parent/'20261225-burn-D77'
os.environ['TMPDIR']=str(HERE)
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load, WDIR
import torch as th
from daughter import Daughter
WT=Path(WDIR)/'model.safetensors'
known='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
log=(SRC/'output.txt').read_text()
lines=log.splitlines()
arms=['stock','zero0','zero1','zero2','gate','route']
N=2048; startseed=7700000; T=80; D=th.float64
start=time.monotonic()
def tick(s):print(f'{time.monotonic()-start:.2f}s {s}',file=sys.stderr,flush=True)
def checksha():
    z=digest(WT);print('Stock weights sha256',z,flush=True);assert z==known and log.count(z)==2
    print('D77-v PREREG.md sha256',digest('PREREG.md'),flush=True)

def init():
    checksha(); m=load(threads=1)
    assert th.get_num_threads()==1 and m.embed.dtype==D and m.embed.device.type=='cpu' and m.id['~']==0
    print('CPU threads',th.get_num_threads(),'torch',th.__version__,'nice',os.nice(0),m.c,flush=True)
    return m

def readpages(m):
    z={a:[] for a in arms}; g={a:[] for a in arms}
    with gzip.open(SRC/'pages.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            a=r['arm']; assert r['seed']==startseed+len(z[a])
            x=m.encode(r['text']);assert m.decode(x)==r['text'] and len(x)==81 and x[0]==0 and 1 not in x
            z[a].append(x); g[a].append(r['copy_share'])
    assert all(len(v)==N for v in z.values())
    return {a:th.tensor(v) for a,v in z.items()},{a:th.tensor(v,dtype=D) for a,v in g.items()}

def readstats(name,n):
    # Gather the sufficient statistics as vectors indexed by seed, for comparisons only.
    src=SRC/(name+'.tsv.gz');assert digest(src) in log
    with gzip.open(src,'rt') as f:
        reader=csv.reader(f,delimiter='\t');h=next(reader); rows=[list(map(float,row)) for row in reader]
    arr=th.tensor(rows,dtype=D).T.contiguous();assert th.isfinite(arr).all() and arr.shape==(len(h),n) and len(set(h))==len(h)
    assert th.equal(arr[0],th.arange(startseed,startseed+n,dtype=D))
    return dict(zip(h[1:],arr[1:]))

def edit(m,arm):
    if arm=='stock':return m
    # A separate table slot is used for single-layer changes. Only scores of that exact head see it.
    q=copy.copy(m); q.W=m.W.copy()
    if arm.startswith('L'):
        layer,head=arm[1],arm[3]; target=f'layers.{layer}.heads.{head}'
        q.W['position.3']=q.W['position.'+head].triu(diagonal=1)
        q._scores=lambda x,name,i:Daughter._scores(q,x,name,3 if name==target else i)
    elif arm not in ['gate','route']:
        pos='position.'+('2' if arm.startswith('no') else arm[-1]); orig=q.W[pos]; p=orig.clone()
        for t in range(len(p)):
            row=p[t,:t+1]
            if arm.startswith('zero'):row.fill_(0.)
            elif arm.startswith('rev'):row.copy_(row.flip(0))
            elif arm.startswith('plus'):row.add_(3.)
            elif arm=='noBase':row.sub_(orig[1,0])
            elif arm=='noSlope':row.fill_(orig[1,0])
            else:raise ValueError(arm)
        assert th.equal(p.triu(1),orig.triu(1))
        if arm.startswith('rev'):assert th.equal(p.sort().values,orig.sort().values)
        q.W[pos]=p
    return q

def distributed(ids,c):
    return c.new_zeros(*ids.shape,384).scatter_add_(2,ids[:,None,:].expand_as(c),c)

def read(m,ids,arm,allstats=False):
    # Ordinary forward() throughout. Hybrids from observed joint slot probabilities:
    # remove P2 by undoing exp(P2) on the causal support and renormalizing.
    cache={}; p=m.forward(ids,cache).exp(); c=cache['copy']; g=c.sum(-1,keepdim=True)
    assert not c.triu(1).any() and (g>0).all() and (g<1).all()
    v=None
    if allstats or arm in ('gate','route'):
        v=(p-distributed(ids,c))/(1-g)
        assert v.amin()>0 and (v.sum(2)-1).abs().max()<1e-9
    if arm in ('gate','route'):
        L=ids.size(1);sc=c*th.exp(-m.W['position.2'][:L,:L].tril());s=sc.sum(-1,keepdim=True)
        if arm=='gate':
            newg=s/(s+1-g);c=c*(newg/g);g=newg
        else:c=sc*(g/s)
        p=(1-g)*v+distributed(ids,c)
    assert (p.sum(2)-1).abs().max()<1e-9
    return p,g.squeeze(-1),v,c/g,cache

def samples(p):
    lp=p.log();lp[:,:,1]=-math.inf
    return (lp/.85).softmax(-1)

def tablecheck(fname,arr,arm,k,num,den):
    name=arm+'.'+k; a=arr[name+'.num']; b=arr[name+'.den'];u=th.as_tensor(num,dtype=D);v=th.as_tensor(den,dtype=D)
    err=float((a-u).abs().max());assert err<1e-8 and (v==b).all(),(fname,name,err,(v!=b).sum().item())
    return err
