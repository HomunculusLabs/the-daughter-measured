"""Independent oracle. No code or data from the worker is evaluated or loaded as model input."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import time, math, hashlib, os, statistics, json
from datetime import datetime
import torch
from torch.nn.functional import linear
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR
from daughter import rms_norm
base = Path('../20261225-burn-D09-repl')
wave = Path('../20261224-wave1-D09')
weight = Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
def log(*a):
    print(*a,flush=True)
    with Path('output.txt').open('a') as f: print(*a,file=f)

def integrity():
    log('Time',stamp(),'D09-repl-v 20261225-burn-D09-repl-v auditing 20261225-burn-D09-repl, source 20261224-wave1-D09')
    text=(base/'output.txt').read_text()
    for f in [Path('PREREG.md'),weight,weight.with_name('config.json'),base/'PREREG.md',base/'analyze.py',base/'brief.md',base/'index_line.txt',base/'output.txt',base/'cue-trials.tsv',base/'poem-sums.tsv',base/'replay.tsv',base/'poem.txt']:
        digest=sha(f)
        log(f,'sha256',digest)
        if f not in [Path('PREREG.md'),base/'brief.md',base/'index_line.txt',base/'output.txt']: assert digest in text
    assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(base/'PREREG.md')=='28023e1d892de988c22ec9a52f3d4493912bdc4a2ecaadbe99b9270833341411'
    assert sha(Path('PREREG.md'))=='a8eef05d59876d216972a64151c274fc57b130a4f41a96cea0c4b396aa254ef7'
    assert sha(base/'output.txt')=='f68eb5b7adf7e09bdade74591345e86f7be6c9506cb02c596b98ad72fa2f7444'
    assert sha(base/'brief.md')=='5565a0e50bad2d42d0a671eded54713cbbb9ece3aa0d24aaf4fb410d519f9e7b'

def ranks(xs):
    order=sorted(range(len(xs)),key=xs.__getitem__)
    result=[0]*len(order)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and xs[order[j]]==xs[order[i]]: j+=1
        for ix in order[i:j]: result[ix]=(i+j-1)/2
        i=j
    return result

def corr(x,y): return statistics.correlation(ranks(x),ranks(y))

def anchor(m):
    log('Original D09-repl phase 1 anchor from stock generate ~ + 80 @ 0.85, seeds 1..24; raw pointer slot not emission')
    poems=[m.generate('~',80,temperature=0.85,seed=i) for i in range(1,25)]
    x=torch.tensor([m.encode(p[:-1]) for p in poems])
    cap={}
    m.forward(x,cache=cap)
    c=cap['copy']; err=0.
    for l in range(1,81):
        f={}; m.forward(x[:3,:l],cache=f)
        err=max(err,float((f['copy'][:,-1]-c[:3,l-1,:l]).abs().max()))
    tab=m.W['position.2']; bias=tab[79,:80].flip(0)
    assert all((tab.diagonal(-k)==bias[k]).all() for k in range(80))
    fmt='/'.join(f'{a:+.2f}' for a in bias[:4]); log('position.2 first four',fmt,'prefix error',err)
    full_budget=c.sum(-1).mean().item()
    t=torch.arange(20,80); k=t[:,None]-torch.arange(80); valid=k>=0
    p=c[:,20:]; a=p.argmax(-1); bare=p.log()-tab[20:80,:80]; b=bare.argmax(-1)
    targets=(x[:,20:,None]==torch.nn.functional.pad(x[:,:-1],(1,0),value=-1)[:,None,:]) & valid
    counts=targets.sum(-1); use=counts.ne(0)
    def success(w): return targets.gather(-1,w.unsqueeze(-1)).squeeze(-1)
    h=success(a); g=success(b)
    n=int(use.sum()); hits=int(h.sum()); rows=a.numel(); unif=float((counts.double()/(t+1))[use].mean())
    near=int((a>=t-2).sum()); near0=float((3./(t+1).double()).mean());
    bc=int((b>=t-2).sum()); unchanged=int((a==b).sum())
    log('t=20..79 all',c.shape[0]*c.shape[1],f'budget {full_budget:.3f}',f'primary {rows}, {hits}/{n} = {hits/n:.3f}, uniform {unif:.3f}, no position {int(g.sum())}/{n} = {int(g.sum())/n:.3f}')
    log(f'near {near}/{rows} = {near/rows:.3f}, uniform {near0:.3f}, no position {bc/rows:.3f}, unchanged {unchanged/rows:.3f}')
    means=[float(p[:,t-20,t-i].mean()) for i in range(21)]
    rho=corr(bias[:21].tolist(),means)
    no_structure=abs(rho)<.30 and .8<=near/rows/near0<=1.25
    verdict='NO STRUCTURE' if no_structure else ['REFUTED','PARTIALLY SUPPORTED','SUPPORTED'][int(near/rows>=.50)+int(rho>=.70)]
    log(f'D09 offset near 0.50 rho 0.70 bars, Spearman k=0..20 {rho:.3f}: {verdict}')
    buckets=torch.tensor([0,1,2,5,10,79]); cnt=torch.bincount(torch.bucketize((t-a).flatten(),buckets)).tolist()
    byoffset=torch.bincount(torch.bucketize(k[valid],buckets),weights=p.sum(0)[valid])
    frac=' '.join(f'{v:.3f}' for v in byoffset/byoffset.sum()); log('argmax',*cnt,'mass fractions',frac)
    diff=(bare.masked_fill(~targets,0.).sum(-1)/counts - bare.masked_fill(targets | ~valid,0.).sum(-1)/(t+1-counts))[use]
    log(f'content advantage nats: query {diff.mean():+.2f}, match {(diff*counts[use]).sum()/counts.sum():+.2f}')
    log(f'budget present {p.sum(-1)[use].mean():.3f}, absent {p.sum(-1)[~use].mean():.3f}')
    last=(targets.long()*torch.arange(80)).max(-1).values
    for name,w in [('stock',a),('no table',b)]:
        good=success(w)&(counts>1); log(name,'latest multi',int(((w==last)&good).sum()),'of',int(good.sum()),f'{(w[good]==last[good]).double().mean():.3f}')
    ok=[err<=1e-9,c.shape[0]*c.shape[1]==1920,round(full_budget,3)==.261,fmt=='+0.39/+0.70/+0.39/+0.21',rows==1440,n==1032,hits==834,round(hits/n,3)==.808,round(unif,3)==.095,round(int(g.sum())/n,3)==.855,round(near/rows,3)==.208,round(near0,3)==.068,round(bc/rows,3)==.077,round(unchanged/rows,3)==.603,round(rho,3)==.698,verdict=='REFUTED',cnt==[29,62,209,432,222,486],frac=='0.009 0.032 0.092 0.182 0.158 0.528']
    log(f'Independent anchor {sum(ok)}/{len(ok)}'); assert all(ok)

# Independent step generator: cache a projected key by its UNshifted position;
# apply the left half's delay on dot products. Use stock norm, embeddings, readout.
def gen(m,seeds):
    W=m.W; n=len(seeds); d=m.c['width']; h=d//2
    idx=torch.zeros((n,81),dtype=torch.long)
    gs=[torch.Generator().manual_seed(i) for i in seeds]
    mem={}
    def attend(z,name,index,t):
        if name not in mem:
            mem[name]=[z.new_empty((n,80,h)),z.new_empty((n,80,h)),z.new_empty((n,80,d))]
        prior,local,vals=mem[name]
        loc=linear(z,W[name+'.k']); prior[:,t],local[:,t]=loc.split(h,1)
        left,right=linear(z,W[name+'.q']).unsqueeze(2).chunk(2,1)
        raw=(local[:,:t+1] @ right).squeeze(2)
        if t: raw[:,1:]+=(prior[:,:t] @ left).squeeze(2)
        raw=raw/math.sqrt(d)+W[f'position.{index}'][t,:t+1]
        if name=='pointer': return raw
        vals[:,t]=linear(z,W[name+'.v'])
        context=(raw.softmax(1).unsqueeze(1) @ vals[:,:t+1]).squeeze(1)
        return linear(context,W[name+'.o'])
    for t in range(80):
        x=m.embed[idx[:,t]]
        for l in range(m.c['layers']):
            y=rms_norm(x); p=f'layers.{l}'
            x=x+sum(attend(y,p+f'.heads.{i}',i,t) for i in range(m.c['heads']))
            x=x+linear(linear(rms_norm(x),W[p+'.first']).relu(),W[p+'.second'])
        y=rms_norm(x); word=linear(y,m.unembed,W['bias'][t]); copy=attend(y,'pointer',2,t)
        q=torch.hstack((word,copy)).softmax(1)
        v=len(m.vocab); pr=q[:,:v].scatter_add(1,idx[:,:t+1],q[:,v:]).log()
        pr[:,1]=-torch.inf
        idx[:,t+1]=torch.stack([torch.multinomial(row,1,generator=r) for row,r in zip((pr/.85).softmax(1),gs)]).flatten()
    return idx

@torch.inference_mode()
def main():
    integrity(); started=time.monotonic()
    try: m=load(threads=1)
    except Exception as e:
        log('blocked:',repr(e)); raise
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.device,m.embed.dtype)
    assert m.embed.dtype==torch.float64 and not m.embed.is_cuda and torch.get_num_threads()==1 and os.nice(0)>=15
    anchor(m)
    log('Phase 2: generate 2048 fresh poems, seeds 1709257101..1709259148; cross-check against stock first 8')
    hh=hashlib.sha256(); n=0
    with Path('ids.jsonl').open('w',buffering=1) as f:
        for start in range(1709257101,1709259149,64):
            seeds=range(start,min(start+64,1709259149)); batch=gen(m,seeds)
            for s,row in zip(seeds,batch.tolist()):
                assert row[0]==0 and 1 not in row
                p=m.decode(row)
                if n<8: assert p==m.generate('~',80,temperature=.85,seed=s)
                n+=1
                hh.update(p.encode()); print(json.dumps([s,row]),file=f)
            if n==64 or n%256==0: log('generated',n,stamp(),'elapsed',round(time.monotonic()-started,2))
    log('Generated',n,'full independent corpus digest',hh.hexdigest(),'8 complete stock samples identical')
    assert n==2048 and hh.hexdigest() in (base/'output.txt').read_text()
    ritual=m.generate('~',80,temperature=.85,seed=20261225); Path('poem.txt').write_text(ritual)
    log('ritual 20261225',sha(Path('poem.txt'))); assert (base/'poem.txt').read_text()==ritual
    log('generation done',stamp(),sha(weight))
if __name__=='__main__': main()
