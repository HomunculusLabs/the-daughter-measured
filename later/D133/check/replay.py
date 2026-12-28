"""Audit D133 RNG sample-by-sample. CPU only. Run using dpy inside -v.
The only reuse from the worker is the fast unforked stock function in a local
copy, to propose texts NOT retained by D133. Every token of these proposals
and every retained trajectory is rechecked with the installed stock forward
and scalar stock multinomial. Never import a worker notebook or run main().
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
import json, time
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, WDIR
import torch
printfile=open('replay.log','w',encoding='utf8')
def say(*a):
    print(*a,flush=True); print(*a,file=printfile,flush=True)
start=time.monotonic()
root=Path('../20261227-burn-D133')
pin='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def check_weight():
    h=sha256((Path(WDIR)/'model.safetensors').read_bytes()).hexdigest()
    say('model.safetensors SHA256',h); assert h==pin
check_weight()
assert sha256(Path('proposal.py').read_bytes()).hexdigest()=='f03d1e8e1d6374f43177a313e7a8428e664c55fe9df8a1b6cb248b100677de59'
import proposal
m=load(threads=1)
torch.set_grad_enabled(False)
assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
say('Stock forward + torch.multinomial',torch.__version__,m.embed.dtype,'CPU threads',torch.get_num_threads(), 'T=0.85 id 1 masked')
rec=json.loads((root/'receipts.json').read_text())
assert rec['pre']==rec['post']==pin
samples=[json.loads(l) for p in sorted(root.glob('cohort-*.jsonl')) for l in p.read_text().splitlines()]
kept={r['seed']:r for r in samples}
assert len(kept)==len(samples)
screens=dict(rec['screens']); rejections={s:(t,a,n) for s,t,a,n in rec['rejected']}
# Instead of subtracting scattered probability mass, actually block copy logits on muted queries only.
base=m._scores
mask=None
def conditional(x,name,index):
    raw=base(x,name,index)
    if name=='pointer' and mask is not None:
        raw.masked_fill_(mask.unsqueeze(-1),-torch.inf)
    return raw
m._scores=conditional
# All 128 queries on the first page are valid, then queries 64..127 on a 64-token stride.
# Given any one causal prefix the next token is a deterministic function of the RNG state.
# Advancing each state by the matching scalar multinomial reproduces sampling by induction.
def audit(seed,text,first,off,rng):
    global mask
    ids=m.encode(text)
    assert ids[0]==0 and 1 not in ids and m.decode(ids)==text
    # `first` = number of generated characters already accepted (excluding starter).
    end=len(ids)-1
    left=max(0,64*(first//64-1))
    windows=[]; bounds=[]
    while left<end:
        j0=max(left+(64 if left else 0),first)
        j1=min(left+128,end)
        windows.append(ids[left:left+128]+[0]*max(0,128-len(ids)+left))
        bounds.append((left,j0,j1))
        if j1==end: break
        left+=64
    positions=torch.tensor([w[0] for w in bounds])[:,None]+torch.arange(128)
    mask=(positions>=first)&(positions<first+off) if off else None
    logs=m.forward(torch.tensor(windows)); mask=None
    logs[...,1]=-torch.inf
    probs=(logs/0.85).softmax(-1)
    pos=first; checkpoint=None
    for k,(left,lo,hi) in enumerate(bounds):
        assert pos==lo
        for p in probs[k,lo-left:hi-left]:
            choice=int(torch.multinomial(p,1,generator=rng))
            pos+=1
            assert choice==ids[pos],(seed,pos,first,off,choice,ids[pos])
            if first==0 and seed in kept and pos==kept[seed]['t']: checkpoint=rng.get_state()
    assert pos==end
    return end-first,checkpoint

def passage(s):
    grams=[s[i:i+4] for i in range(len(s)-3)]
    e=[0]*3+[int(g in grams[max(0,i-32):i]) for i,g in enumerate(grams)]
    return next((end for end in range(64,len(s)+1) if sum(e[end-64:end])>=32),None),sum(e[-64:])

def rng(seed):return torch.Generator().manual_seed(seed)
assert m.generate('~',80,.85,20261227)+'\n'==(root/'poem.txt').read_text()
say('ritual seed 20261227: 80 stock draws exact')
known=0; fork=0; lengths={i:0 for i in (0,8,32,64,128)}
for i,r in enumerate(samples):
    seed=r['seed']; src=r['source']; t=r['t']
    if seed in screens:
        assert len(src)==641 and screens[seed]==t==passage(src[1:])[0]
    else:
        hit,last=passage(src[1:t+1]); assert hit is None and last<16
    k,state=audit(seed,src,0,0,rng(seed)); known+=k
    assert state is not None
    for d in lengths:
        g=rng(seed); g.set_state(state)
        txt=r['branches'][str(d)]; assert len(txt)==(256 if not d else d+128)
        k,_=audit(seed,src[:t+1]+txt,t,d,g)
        fork+=k; lengths[d]+=k
    if (i+1)%96==0: say('retained records checked',i+1, 'seconds',round(time.monotonic()-start,2))
say('stored source draws exact',known,'fork draws exact incl m=0',fork,'by duration',lengths)
missing=[s for s in screens if s not in kept]+list(rejections)
assert len(set(missing))==len(missing) and not set(kept).intersection(missing)
extra=0
say('Replay unsaved screen and rejection records: fast stock proposals, independent causal replay of each draw',len(missing))
for b in range(0,len(missing),32):
    seeds=missing[b:b+32]; n=[640 if s in screens else rejections[s][0] for s in seeds]
    texts=proposal.stock(m,seeds,max(n))
    for s,txt,size in zip(seeds,texts,n,strict=True):
        txt=txt[:size+1]; k,_=audit(s,txt,0,0,rng(s)); extra+=k
        first,last=passage(txt[1:])
        if s in screens: assert first==screens[s],(s,first,screens[s])
        else: assert (size,first,last)==rejections[s] and (first is not None or last>=16)
        if s==13327001: assert txt==m.generate('~',640,.85,s)
    if (b//32)%4==0: say('checked additional records',b+len(seeds),'seconds',round(time.monotonic()-start,2))
say('unsaved draws exact',extra, 'screened',len(screens),'alarms',sum(x is not None for x in screens.values()),'matched',len(kept)//2,'donors',rec['donors'],'rejected',len(rejections))
say('Total checked source + branch draws including shared text and unused lookahead',known+fork+extra,'mismatches 0; stock generate seed 13327001 640 exact')
check_weight(); say('REPLAY PASS seconds',round(time.monotonic()-start,2))
