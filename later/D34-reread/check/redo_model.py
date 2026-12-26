"""Reference generation of all D34 reading candidates, including rejects; dpy only."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, json, re, hashlib, copy, time, itertools
assert Path(__file__).resolve().parent == Path.cwd()
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch
from datetime import datetime
sys.stdout.reconfigure(line_buffering=True)
SRC=Path('../20261224-wave4-D34'); NEW=Path('../20261225-burn-D34-reread')
sha=lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
print('REFERENCE replay',datetime.now().astimezone().isoformat(),'verification plan',sha('PREREG.md'))
print('weights before',sha(weight)); assert sha(weight)==expected
net=load(threads=1)
print('threads',torch.get_num_threads(),'nice',os.nice(0),'device',net.embed.device,'dtype',net.embed.dtype)
assert torch.get_num_threads()==1 and net.embed.device.type=='cpu' and os.nice(0)>=15
assert net.generate('~',80,temperature=0.85,seed=20261225)==(NEW/'poem.txt').read_text().rstrip('\n')
print('stock ritual 20261225 exact',sha(NEW/'poem.txt'))
# Same public forward and sampling code, alternate score path on the CUT instance only.
# Mask if key is ~, query is 。 and both belong to the same ordinal stanza.
alt=copy.copy(net)
def forward(ids,cache=None):
    tilde=ids.eq(net.id['~']); period=ids.eq(net.id['。'])
    group=tilde.long().cumsum(-1)
    alt.edge=(group[:,:,None]==group[:,None,:]) & tilde[:,None,:] & period[:,:,None]
    assert torch.equal(alt.edge.sum(2),period.long())
    return type(net).forward(alt,ids,cache)
def scores(x,name,index):
    raw=net._scores(x,name,index)
    return raw.masked_fill(alt.edge, -torch.inf) if name=='layers.0.heads.0' else raw
alt._scores=scores; alt.forward=forward

def render(s,sh):
    assert len(s)==81 and s[0]=='~'
    if sh==2: return s.replace('\n','⏎')
    # Use runs of layout delimiters, not the original character loop.
    return re.sub(r'([。，？！])/+',r'\1',re.sub('[ ~\n]+','/',s)).strip('/')

def fresh(seed):
    return [m.generate('~',80,temperature=0.85,seed=seed) for m in (net,alt)]

with torch.inference_mode(), open('redo_candidates.jsonl','w') as ledger:
    for sh,base,last,count,design_seed in [(1,3410001,3410221,120,340034),(2,3420001,3420097,60,340035)]:
        keep=[]
        for seed in range(base,last+1):
            raw=fresh(seed); fields=[render(x,sh) for x in raw]
            use=fields[0][:40]!=fields[1][:40]
            assert min(map(len,fields))>=40
            ledger.write(json.dumps([sh,seed,use,*raw],ensure_ascii=False)+'\n')
            if use: keep.append((seed,fields))
            if (seed-base+1)%40==0:
                ledger.flush(); print('through',seed,'kept',len(keep),'elapsed_s',round(time.monotonic()-start,1))
        assert len(keep)==count and keep[-1][0]==last
        rnd=torch.Generator().manual_seed(design_seed)
        order=torch.randperm(count,generator=rnd).tolist()
        swaps=torch.randint(2,(count,),generator=rnd).tolist()
        names=[''.join(t) for t in itertools.product('abcdefghjkmnpqrstuvwxyz',repeat=2)]
        tags=iter([names[j] for j in torch.randperm(len(names),generator=rnd).tolist()])
        view=''; chosen=[]
        for number,(k,swap) in enumerate(zip(order,swaps),1):
            seed,fields=keep[k]; chosen.append(seed)
            view+=f'#{number}\n{next(tags)}  {fields[swap]}\n{next(tags)}  {fields[1-swap]}\n\n'
        assert view.encode()==(SRC/f'sheet{sh}.txt').read_bytes()
        print(f'Sheet {sh}: stock ON vs CUT from ~ T=0.85 n=80, pointer on; first {count} qualifying seeds from {base} through {last} by displayed character 40; {last-base+1} tried; {last-base+1-count} rejected; complete tagged sheet byte-exact; sha256 {sha(SRC/f"sheet{sh}.txt")}')
print('redo_candidates.jsonl',sha('redo_candidates.jsonl'))
assert sha(weight)==expected
print('weights after',sha(weight),'REFERENCE PASS',datetime.now().astimezone().isoformat())
