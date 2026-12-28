"""D170 sampling. Run with the campaign dpy from this directory (also called
by analyze.py on a clean run). Per-poem stock RNG; cached single-query reader
uses the same delayed-half key convention as daughter.py / D47-repl.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, math, os, time, traceback
from pathlib import Path
from datetime import datetime
import torch as t

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR
import daughter

WEIGHT = Path(WDIR)/'model.safetensors'
CONFIG = Path(WDIR)/'config.json'
LOCK = {WEIGHT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        Path('PREREG.md'):'d42aa3e2fe399ec3664a15c83b878e5740d762ee59f7706ee36399491c2c0f3a'}
B, NT, NP, NM, T = 48,32,32,64,80
WIDTH = NT+NP+NM
FIRST = 1702710001
DT = t.float64
TEMP = .85
FRESH = Path('pages.jsonl')
LOG = Path('sampling.txt')

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def check(phase,emit):
    for path,wanted in LOCK.items():
        h = sha(path); emit(phase, path.name, 'sha256',h)
        assert h==wanted

def model():
    t.set_num_interop_threads(1)
    m = load(threads=1)
    assert t.get_num_threads()==1 and t.get_num_interop_threads()==1 and os.nice(0)>=15
    assert m.embed.device.type=='cpu' and m.embed.dtype==DT and m.c['width']==128
    assert m.c['layers']==m.c['heads']==2 and len(m.vocab)==384 and m.id['~']==0
    return m

def parse(m,text):
    a = [m.id[c] for c in text]
    assert 1 not in a and len(a)==T+1 and a[0]==0 and m.decode(a)==text
    return a

class KV:
    def __init__(self, m, prefix, h, n, pointer=False):
        self.pointer = pointer
        self.pos = m.W[f'position.{h}']
        self.w = t.cat([m.W[f'{prefix}.{p}'] for p in ('qk' if pointer else 'qkv')]).T.contiguous()
        self.k = t.empty(n,T,128,dtype=DT)
        self.prev = t.zeros(n,64,dtype=DT)
        if not pointer:
            self.v = t.empty_like(self.k)
            self.o = m.W[f'{prefix}.o'].T
    def __call__(self, x, j):
        q,k,*v = (x@self.w).split(128,1)
        self.k[:,j,:64] = self.prev
        self.k[:,j,64:] = k[:,64:]
        self.prev.copy_(k[:,:64])
        s = (self.k[:,:j+1]@q.unsqueeze(2)).squeeze(2)/math.sqrt(128)+self.pos[j,:j+1]
        if self.pointer: return s
        self.v[:,j] = v[0]
        return (s.softmax(1).unsqueeze(1)@self.v[:,:j+1]).squeeze(1)@self.o

def draw(m,seeds):
    n = len(seeds)
    rng = [t.Generator().manual_seed(s) for s in seeds]
    heads = [[KV(m,f'layers.{l}.heads.{i}',i,n) for i in range(2)] for l in range(2)]
    pointer = KV(m,'pointer',2,n,True)
    ids = t.zeros(n,T+1,dtype=t.long)
    probs = t.empty(n,T,len(m.vocab),dtype=DT)
    norm = daughter.rms_norm
    for j in range(T):
        x = m.embed[ids[:,j]]
        for l,(left,right) in enumerate(heads):
            h = norm(x)
            x = x + (left(h,j)+right(h,j))
            x = x + (norm(x)@m.W[f'layers.{l}.first'].T).relu()@m.W[f'layers.{l}.second'].T
        x = norm(x)
        logits = x@m.unembed.T+m.W['bias'][j]
        both = t.cat([logits,pointer(x,j)],1).softmax(1)
        p = both[:,:384].scatter_add(1,ids[:,:j+1],both[:,384:])
        probs[:,j] = p
        lp = p.log(); lp[:,1] = -t.inf
        dist = (lp/TEMP).softmax(1)
        ids[:,j+1] = t.cat([t.multinomial(z,1,generator=g) for z,g in zip(dist.unbind(),rng)])
    return ids,probs

def role(i): return 'target' if i<NT else ('P' if i<NT+NP else 'M')

@t.inference_mode()
def run(m=None):
    start = time.monotonic()
    with LOG.open('w',encoding='utf8') as log:
        def emit(*args):
            print(*args,file=log,flush=True); print(*args,flush=True)
        emit('D170 sampling',now())
        check('SAMPLING START',emit)
        try:
            if m is None: m = model()
            for p in (Path('sample.py'),Path(daughter.__file__),CONFIG): emit(p.name,'sha256',sha(p))
            emit('torch',t.__version__,'CPU',m.embed.dtype,'threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'nice',os.nice(0))
            emit(f'{B} blocks x ({NT} target + {NP} P + {NM} M) = {WIDTH*B} poems; ~ plus {T} draws at {TEMP}; seeds {FIRST}..{FIRST+B*WIDTH-1}')
            err = 0.; checks = 0
            with FRESH.open('w',encoding='utf8') as out:
                for b in range(B):
                    seeds = range(FIRST+b*WIDTH,FIRST+(b+1)*WIDTH)
                    ids,probs = draw(m,seeds)
                    for j in range(0,WIDTH,16):
                        rows = slice(j,j+16)
                        e = float((m.forward(ids[rows,:-1]).exp()-probs[rows]).abs().max())
                        assert e<1e-9
                        err = max(e,err)
                    for i,row in enumerate(ids.tolist()):
                        text = m.decode(row)
                        assert parse(m,text)==row
                        if b in (0,B//2,B-1) and i in (0,NT,WIDTH-1):
                            assert text==m.generate('~',T,temperature=TEMP,seed=seeds[i])
                            checks+=1
                        print(json.dumps(dict(seed=seeds[i],block=b,role=role(i),text=text),ensure_ascii=False),file=out)
                    if b==0 or (b+1)%8==0:
                        out.flush(); emit('generated blocks',b+1,'elapsed seconds',round(time.monotonic()-start,2))
            emit('stock.generate exact replays',checks,'stock.forward probability vectors',B*WIDTH*T,'max entry error',f'{err:.4e}')
            emit(FRESH.name,'sha256',sha(FRESH))
            Path('poem.txt').write_text(m.generate('~',80,temperature=TEMP,seed=20261227)+'\n',encoding='utf8')
            emit('outside sample poem.txt seed 20261227 sha256',sha('poem.txt'))
        except Exception:
            traceback.print_exc(file=log); raise
        finally: check('SAMPLING END',emit)
        emit('sampling PASS',now())

if __name__=='__main__': run()
