"""Read-only audit inputs. Independent stock pass via real torch.multinomial, not an exponential-race approximation."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, gzip, hashlib, os, time, copy
import torch as t
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
HOME=Path.cwd()
assert HOME.name=='20261225-burn-D37-repl-v'
REPL=HOME.parent/'20261225-burn-D37-repl'
ORIG=HOME.parent/'20261224-wave4-D37'
RAW=(REPL/'output.txt').read_text()
W=Path(WDIR)/'model.safetensors'
START={'anchor':3700001,'fresh':174392001}
ARMS=['intact','table','m0','m1','ptr']
N=4000
T=80
CUES=['歲','夜','年','我是']
when=time.monotonic()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stamp(s):print(s, 'elapsed %.1fs'%(time.monotonic()-when),flush=True)
def gate(note):
    for f in [W,REPL/'PREREG.md',HOME/'PREREG.md']:
        d=sha(f)
        stamp(f'{note} {f.parent.name}/{f.name} SHA256 {d}')
        if f==W: assert d=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
        elif f.parent==REPL:assert d=='12f9375a3c17c9d4bf4c61569f3e4095f0bcbeb4a7adcbf973e156bb31d34084'
        else:assert d=='7aae783bf65fab10d143891a168ef2bbb4622bb43b85e586db883c41ccb9987a'

def reader(arm='intact'):
    m=load(threads=1)
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    assert t.equal(m.W['bias'], m.W['bias'][0].expand_as(m.W['bias']))
    if arm=='table': m.embed=m.W['input.word'].transpose(0,1)
    # Null the input to each feedforward, or each attention value, not the output matrix.
    for l in range(m.c['layers']):
        if arm in [f'm{l}','bare']:m.W[f'layers.{l}.first'].zero_()
        if arm in [f'a{l}','bare']:
            for h in range(m.c['heads']):m.W[f'layers.{l}.heads.{h}.v'].zero_()
    if arm in ['ptr','bare']:m.W['position.2'].fill_(-t.inf)
    return m

def data(m,phase,a):
    p=ORIG/f'corpus-{a}.txt.gz' if phase=='anchor' else REPL/f'fresh-{a}.txt.gz'
    assert sha(p) in RAW
    txt=gzip.decompress(p.read_bytes()).decode().split('\n')
    assert not txt.pop() and len(txt)==N
    poems=[s.replace('⏎','\n') for s in txt]
    assert all(s[0]=='~' and len(s)==T+1 for s in poems)
    ids=t.tensor(list(map(m.encode,poems)),dtype=t.int64)
    assert not ids.eq(1).any()
    return ids

def free_counts(m,seq):
    # Direct string counts of the distinct unigrams / bigram and their nonoverlapping successors.
    return t.tensor([[[s[:-1].count(q),s.count(q+'月')] for q in CUES] for s in map(m.decode,seq.tolist())],dtype=t.long)

def run_fixed(phase):
    stock=reader(); moon=stock.id['月'];v=len(stock.vocab)
    ids=data(stock,phase,'intact')[:,:T]
    full={}; byinput={}; free=[]
    for a in ARMS+['a0']:
        model=reader(a)
        if a in ARMS:
            pages=data(model,phase,a)
            for k in [0,137,2000,N-1]:
                poem=model.generate('~',T,temperature=.85,seed=START[phase]+k)
                assert model.encode(poem)==pages[k].tolist(),(a,k)
            free.append(free_counts(stock,pages))
            stamp(f'{phase} {a} direct generate 4/4 incl. original 3/3; free counts n,月 in {CUES}: {free[-1].sum(0).tolist()}')
        prob=t.empty(N,T)
        sums=t.zeros(v,v)
        if a=='intact': sample=t.empty(N,T)
        for start in range(0,N,25):
            ix=slice(start,start+25); x=ids[ix]
            lp=model.forward(x); pp=t.exp(lp)
            prob[ix]=pp[:,:,moon]
            sums.index_add_(0,x.reshape(-1),pp.reshape(-1,v))
            if a=='intact':
                lp[:,:,1]=-t.inf
                sample[ix]=(lp/.85).softmax(-1)[:,:,moon]
        full[a]=prob; byinput[a]=sums
        stamp(f'{phase} {a} fixed stock score complete n={prob.numel()} mean P(月 after 歲)={100*prob[ids==stock.id["歲"]].mean():.8f}%')
    full['sample']=sample
    # Sufficient statistics from my pass alone, no model tensors.
    t.save((t.stack(free,1),full,byinput),HOME/f'check-{phase}.pt')
    stamp(phase+' ALL STOCK SCORES RECORDED')

def full_replay(phase):
    # Check every archived draw against stock.forward using the public sampler's actual RNG API.
    # Draws on a page are causal and condition on the exact previous drawn symbols checked here.
    tested=0; misses=0
    for a in ARMS:
        m=reader(a); seq=data(m,phase,a); nwrong=0
        for i in range(0,N,20):
            page=seq[i:i+20];lp=m.forward(page[:,:-1]);lp[:,:,1]=-t.inf
            p=(lp/.85).softmax(-1)
            drawn=[]
            for row,dists in enumerate(p.unbind()):
                rand=t.Generator().manual_seed(START[phase]+i+row)
                drawn.append(t.cat([t.multinomial(d,1,generator=rand) for d in dists.unbind()]))
            nxt=t.stack(drawn); nwrong+=int((nxt!=page[:,1:]).sum()); tested+=nxt.numel()
        stamp(f'{phase} {a} actual multinomial prefix replay {N*T} draws, mismatches {nwrong}')
        misses+=nwrong
    stamp(f'{phase} {tested} draws across {len(ARMS)} arms, {misses} mismatches')
    assert not misses

if __name__=='__main__':
    gate('start');stamp(f'{t.__version__} CPU threads={t.get_num_threads()} nice={os.nice(0)} script sha256 {sha(__file__)}')
    if 'replay' in sys.argv:
        for k in START:full_replay(k)
    else:
        for k in START:run_fixed(k)
    gate('end');stamp('PASS')
