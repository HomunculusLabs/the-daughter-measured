"""Run-local constants and stock reference operations; no model files are written."""
import sys
sys.dont_write_bytecode = True
import os, hashlib, gzip, time, copy
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd() and HERE.name == '20261225-burn-D37-repl'
ORIG = HERE.parent / '20261224-wave4-D37'
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
from common import load, WDIR
WPATH = Path(WDIR) / 'model.safetensors'
DIGEST = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = '12f9375a3c17c9d4bf4c61569f3e4095f0bcbeb4a7adcbf973e156bb31d34084'
ARMS = ('intact','table','m0','m1','ptr')
CUES = ('歲','夜','年','我是')
START = {'anchor':3700001,'fresh':174392001}
SIZE, T, TEMP = 4000, 80, 0.85
F = torch.float64
start = time.monotonic()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def log(*args):
    print(*args, flush=True)

def elapsed():
    return f'{time.monotonic()-start:.1f}s'

def audit(label):
    w, r = sha(WPATH), sha('PREREG.md')
    log(label, 'weights sha256', w)
    log(label, 'PREREG sha256', r)
    assert w == DIGEST and r == REG

def stock(arm='intact'):
    # Change a newly loaded reference instance only, never the shared weights.
    m = load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F
    assert torch.equal(m.W['bias'][0].expand_as(m.W['bias']),m.W['bias'])
    if arm == 'table':
        m.embed = m.W['input.word'].T
    if arm in ('m0','m1','bare'):
        for i in range(2):
            if arm in (f'm{i}','bare'):
                key=f'layers.{i}.second'
                m.W[key]=torch.zeros_like(m.W[key])
    if arm in ('a0','bare'):
        for i in range(2 if arm=='bare' else 1):
            for j in range(2):
                key=f'layers.{i}.heads.{j}.o'
                m.W[key]=torch.zeros_like(m.W[key])
    if arm in ('ptr','bare'):
        m.W['position.2']=torch.full_like(m.W['position.2'], -torch.inf)
    return m

def textpath(phase,arm):
    return (ORIG/f'corpus-{arm}.txt.gz' if phase=='anchor' else HERE/f'fresh-{arm}.txt.gz')

def pages(m,phase,arm):
    with gzip.open(textpath(phase,arm),'rt',encoding='utf8') as stream:
        seq = torch.tensor([[m.id[c] for c in s.rstrip('\n').replace('⏎','\n')] for s in stream])
    assert seq.shape==(SIZE,T+1) and (seq[:,0]==m.id['~']).all() and (seq!=1).all()
    return seq

def savepages(m,arm,seq):
    # A literal newline in the poetry is escaped by a token outside her alphabet.
    assert '⏎' not in m.id
    payload = ''.join(m.decode(r).replace('\n','⏎')+'\n' for r in seq.tolist()).encode()
    textpath('fresh',arm).write_bytes(gzip.compress(payload, compresslevel=4,mtime=0))
    assert torch.equal(seq,pages(m,'fresh',arm))

def seeded_exp(first, n, v):
    # CPU multinomial's one-draw exponential race. Keep each individual call size
    # and RNG stream, and check against actual generate() + archived texts.
    a=torch.empty((n,T,v),dtype=F)
    for row in range(n):
        gen=torch.Generator().manual_seed(first+row)
        for x in a[row].unbind(): x.exponential_(generator=gen)
    return a

def sampler(lp):
    lp=lp.clone()
    lp[...,1]=-torch.inf
    return (lp/TEMP).softmax(-1)

def preds(m, seq):
    # Returned in order 歲, 夜, 年, 我是, 冬, 明, 歲歲, 年歲, other→歲.
    x=seq[:,:-1]
    prev=torch.full_like(x,-1)
    prev[:,1:]=x[:,:-1]
    s, y = m.id['歲'],m.id['年']
    return torch.stack([x==s, x==m.id['夜'], x==y,
                        (x==m.id['是']) & (prev==m.id['我']),
                        x==m.id['冬'], x==m.id['明'],(x==s)&(prev==s),
                        (x==s)&(prev==y),(x==s)&(prev!=y)&(prev!=s)],-1)

def counts(m, seq):
    mask=preds(m,seq)[...,:4]
    return torch.stack([mask.sum(1),(mask & (seq[:,1:]==m.id['月']).unsqueeze(-1)).sum(1)],2)

def book(v):
    return dict(moon=torch.empty((SIZE,T),dtype=F),
                totals=torch.zeros((v,v),dtype=F))

def record(summary, m, x, b, p):
    summary['moon'][b:b+len(p)] = p[...,m.id['月']]
    summary['totals'].index_add_(0,x.flatten(),p.flatten(0,1))

def spotcheck(m, phase, seq):
    n=0
    for i in (0, SIZE//2, SIZE-1):
        text=m.generate('~',n=T,temperature=TEMP,seed=START[phase]+i)
        assert m.encode(text)==seq[i].tolist(), (phase,i)
        n+=1
    return n
