"""D179 phase A: generate text only. Run with the assigned dpy, then dpy analyze.py.

The incremental stock writer follows daughter.py; cache and joint projection
optimization adapted from 20261227-burn-D110/analyze.py. No score from this
process is used by the experiment. Phase B replays all draws with stock forward.
"""
import sys
sys.dont_write_bytecode = True
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import torch
sys.path.insert(0, str(Path('../../tools').resolve()))
import common
from daughter import rms_norm

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(common.WDIR)/'model.safetensors'
WPIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
RPIN = '67a87fc11be4ec1e6c0d113d47d063fa84a585dd31b517150082565e8fc535af'
FIRST, N, T, BATCH, TEMP = 917942001, 2560, 80, 64, 0.85
PAGES = Path('stock.jsonl')

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def pins():
    w, r = digest(WEIGHTS), digest('PREREG.md')
    assert w == WPIN and r == RPIN
    return dict(weights_sha256=w, PREREG_sha256=r, pages_py_sha256=digest('pages.py'),
                daughter_py_sha256=digest(Path(common.ROOT)/'daughter.py'))

def load():
    torch.set_default_dtype(torch.float64)
    m = common.load(threads=1)
    assert torch.get_num_threads() == 1 and os.nice(0) >= 15
    assert m.embed.dtype == torch.float64 and m.embed.device.type == 'cpu'
    assert (m.id['~'], m.id['＊'], len(m.vocab), m.c['width']) == (0,1,384,128)
    return m

def streams(first,n):
    return [torch.Generator().manual_seed(s) for s in range(first, first+n)]

def draw(p, rng):
    return torch.cat([torch.multinomial(row, 1, generator=gen) for row,gen in zip(p,rng,strict=True)])

def sampler(logp):
    z = logp / TEMP
    z[...,1] = -torch.inf
    return z.softmax(-1)

def generate(m,start):
    n = BATCH
    W = m.W
    x = torch.zeros((n, T+1),dtype=torch.long)
    rng = streams(start,n)
    # Keys delayed in the left half only. The prompt's preceding half is zero.
    keys = torch.zeros(5,n,T+1,128)
    values = torch.empty(4,n,T,128)
    def lookup(i,index,t,q,k):
        keys[i,:,t+1,:64] = k[:,:64]
        keys[i,:,t,64:] = k[:,64:]
        z = torch.bmm(keys[i,:,:t+1],q[:,:,None]).squeeze(-1)
        return z/math.sqrt(128) + W[f'position.{index}'][t,:t+1]
    heads = []
    for layer in range(2):
        names=[f'layers.{layer}.heads.{h}.' for h in range(2)]
        heads.append((torch.cat([W[name+tag] for name in names for tag in 'qkv']).T.contiguous(),
                      torch.cat([W[name+'o'] for name in names],1).T.contiguous()))
    output = torch.cat([m.unembed,W['pointer.q'],W['pointer.k']]).T.contiguous()
    for t in range(T):
        h = m.embed[x[:,t]]
        for layer,(inp,out) in enumerate(heads):
            projections=(rms_norm(h)@inp).split(128,dim=1)
            read=[]
            for index in range(2):
                i=2*layer+index
                q,k,v=projections[3*index:3*index+3]
                a=lookup(i,index,t,q,k).softmax(-1)
                values[i,:,t]=v
                read.append(torch.bmm(a[:,None],values[i,:,:t+1]).squeeze(1))
            h=h+torch.cat(read,dim=1)@out
            h=h+(rms_norm(h)@W[f'layers.{layer}.first'].T).relu()@W[f'layers.{layer}.second'].T
        vocab,q,k=(rms_norm(h)@output).split((384,128,128),dim=1)
        joint=torch.cat((vocab+W['bias'][t],lookup(4,2,t,q,k)),dim=1).softmax(1)
        p=joint[:,:384].scatter_add(1,x[:,:t+1],joint[:,384:])
        x[:,t+1]=draw(sampler(p.log()),rng)
    return [m.decode(row) for row in x.tolist()]

@torch.inference_mode()
def main():
    assert Path.cwd()==HERE and N%BATCH==0
    meta=dict(start=now(),before=pins(),first=FIRST,n=N,draws=T,temperature=TEMP)
    print('D179 generation start',meta,flush=True)
    m=load()
    with PAGES.open('w',encoding='utf8') as fp:
        for first in range(FIRST,FIRST+N,BATCH):
            for seed,text in enumerate(generate(m,first),first):
                assert text.startswith('~') and '＊' not in text and len(text)==T+1
                fp.write(json.dumps([seed,text],ensure_ascii=False)+'\n')
            if (first+BATCH-FIRST)%512==0:
                print(now(),first+BATCH-FIRST,'poems',flush=True)
    meta.update(end=now(),after=pins(),text_sha256=digest(PAGES),torch=str(torch.__version__),
                threads=torch.get_num_threads(),nice=os.nice(0))
    assert meta['after']==meta['before']
    Path('generation.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('D179 text sealed',meta['end'],meta['text_sha256'],flush=True)

if __name__=='__main__':
    main()
