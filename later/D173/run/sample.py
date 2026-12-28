"""D173 sample. Run from here via the card's dpy, then analyze.py. No external writes."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import time, math, os, hashlib, json
from datetime import datetime
import torch
from torch.nn.functional import linear
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR
from daughter import rms_norm as norm

ROOT = Path.cwd()
WFILE = Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
N,T,V,S = 2048,80,384,128
BANKS = {'recipient':2717300000, 'A':2717310000, 'B':2717320000}
CLOCK=time.monotonic()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def say(*args):
    print(*args,flush=True)
    with Path('output.txt').open('a',encoding='utf8') as f: print(*args,file=f)
def progress(*args): print(*args, 'elapsed %.2fs'%(time.monotonic()-CLOCK), flush=True)
def setup():
    assert ROOT.name=='20261227-burn-D173'
    assert sha(WFILE)==PIN
    try: model=load(threads=1)
    except Exception as e:
        say('blocked:',repr(e)); raise
    assert model.embed.dtype==torch.float64 and model.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15
    assert model.id['~']==0 and model.id['＊']==1 and model.embed.shape==(V,S)
    say('CPU',model.embed.dtype,'torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0))
    return model

def sample(model,seeds):
    """Causal KV cache (D104 convention), shift on insertion. Stock multinomial per seed."""
    w = model.W
    g=[torch.Generator().manual_seed(s) for s in seeds]
    b=len(g)
    ids=torch.zeros((b,T+1),dtype=torch.long)
    keys=model.embed.new_zeros((5,b,T+1,S))
    values=model.embed.new_empty((4,b,T,S))
    def step(z,t,n):
        i=n%2 if n<4 else 2
        name='pointer' if n==4 else f'layers.{n//2}.heads.{i}'
        k=linear(z,w[name+'.k'])
        keys[n,:,t+1,:64] = k[:,:64]
        keys[n,:,t,64:] = k[:,64:]
        q=linear(z,w[name+'.q'])
        score=(keys[n,:,:t+1]@q[:,:,None]).squeeze(-1)/math.sqrt(S)+w[f'position.{i}'][t,:t+1]
        if n==4: return score
        values[n,:,t]=linear(z,w[name+'.v'])
        v=(score.softmax(-1).unsqueeze(1)@values[n,:,:t+1]).squeeze(1)
        return linear(v,w[name+'.o'])
    for t in range(T):
        x=model.embed[ids[:,t]]
        for l in range(2):
            h=norm(x)
            x=x+(step(h,t,2*l)+step(h,t,2*l+1))
            x=x+linear(linear(norm(x),w[f'layers.{l}.first']).relu(),w[f'layers.{l}.second'])
        h=norm(x)
        joint=torch.cat((linear(h,model.unembed,w['bias'][t]),step(h,t,4)),1).softmax(1)
        lp=joint[:,:V].scatter_add(1,ids[:,:t+1],joint[:,V:]).log()
        lp[:,1]=-torch.inf
        p=(lp/.85).softmax(1)
        ids[:,t+1]=torch.cat([torch.multinomial(pi,1,generator=r) for pi,r in zip(p,g)])
    return ids.tolist()

@torch.inference_mode()
def main():
    Path('output.txt').write_text('')
    say(now(),'D173 EIM-1. Natural, fixed-page test following D104; compare D09-repl definition of hits.')
    pins={p:sha(p) for p in [WFILE,WFILE.with_name('config.json'),Path('PREREG.md'),Path('sample.py')]}
    for p,d in pins.items(): say('before sample',p.name,d)
    model=setup()
    say('Each bank', N,'poems from ~ plus',T,'fresh draws, ＊ blocked, temperature 0.85, no slides; t=20..79 per recipient,',N*60,'candidate queries')
    say('2026-12-27 pre-sample fix: escaped percent signs in planning display, no methodological change.')
    say('Planning: 80%% sensitivity at 99%% ~%.5f paired page SD; P(cell >=1 donor at .001) %.5f'%((2.576+.842)/math.sqrt(N),1-.999**N))
    unique=set()
    for name,start in BANKS.items():
        batch=64
        path=Path(name+'.jsonl')
        replay=0
        with path.open('w') as f:
            for s in range(start,start+N,batch):
                rows=sample(model,range(s,s+batch))
                for seed,row in enumerate(rows,s):
                    if seed<start+4:
                        assert model.decode(row)==model.generate('~',80,temperature=.85,seed=seed),seed
                        replay+=1
                    assert len(row)==T+1 and row[0]==0 and 1 not in row and seed not in unique
                    unique.add(seed)
                    print(json.dumps([seed,row],separators=(',',':')),file=f)
                if (s+batch-start)%512==0: progress(name,s+batch-start)
        say(name,'seeds',start,'through',start+N-1,'first',replay,'complete stock generate replays exact.',path.name,sha(path))
    assert len(unique)==N*3
    say('All',len(unique),'seeds distinct.')
    Path('poem.txt').write_text(model.generate('~',80,temperature=.85,seed=20261227),encoding='utf8')
    say('Separate ritual seed 20261227 poem.txt',sha('poem.txt'))
    for p,d in pins.items():
        say('after sample',p.name,sha(p)); assert sha(p)==d
    say(now(),'PASS sample, elapsed %.2fs'%(time.monotonic()-CLOCK))
    Path('sampling.txt').write_bytes(Path('output.txt').read_bytes())

if __name__=='__main__': main()
