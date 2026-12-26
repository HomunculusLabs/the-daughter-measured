"""Independent full-sequence, causal stock-forward rerun, no D100 imports.
The cached outputs are temporary local handoffs to stats.py. Run via dpy.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from datetime import datetime
import time, os, hashlib, json, re
from itertools import product
from collections import Counter
import contextlib
import torch
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR
D = Path('../20261225-burn-D100')
W = Path(WDIR)/'model.safetensors'
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
subjs = ('我','你','')
slots = ('',*'不沒別也還又只真再')
obj = ('你','我','你')
t0 = time.monotonic()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*a): print(*a, 'elapsed %.2f'%(time.monotonic()-t0),datetime.now().astimezone().isoformat(),flush=True)
def pin():
    files = sorted(p for p in D.iterdir() if p.is_file())+[W,W.with_name('config.json'),W.parents[2]/'daughter.py',Path('PREREG.md'),Path('forward.py')]
    return {str(f):sha(f) for f in files}

def panel(poems):
    assert len(poems)==8192
    strata = {c:[] for c in '我你'}
    for i,p in enumerate(poems):
        assert len(p)==81 and p[0]=='~' and '＊' not in p
        hit = next((k for k,ch in enumerate(p) if 12<=k<=60 and ch in strata and p[k-1] in '。~，\n'), None)
        if hit is not None:
            strata[p[hit]].append(dict(poem_index=i,X=p[:hit],realized=p[hit]))
    print('independent eligibility', {c:len(x) for c,x in strata.items()})
    rows = sum([strata[c][:256] for c in '我你'],[])
    assert rows==[json.loads(z) for z in (D/'panel.jsonl').open()]
    assert len(set(q['poem_index'] for q in rows))==512
    xs = [q['X'] for q in rows]
    print('panel exact',len(xs),'stratum size 256; distinct',len(set(xs)),'length %.3f'%(sum(map(len,xs))/len(xs)), Counter(x[-1] for x in xs))
    # Census with overlapping substrings; record separate subject/marker strata.
    patterns = Counter(p[i:i+n] for p in poems for n in [1,2,3,4] for i,c in enumerate(p) if i+n<=len(p) and c in '不沒別我你愛也還又只真再')
    for slot in slots:
        words=[s+slot+'愛'+o for s,o in [('',''),('','你'),('我',''),('我','你'),('你',''),('你','我')]]
        print('raw support',slot or '∅',*(w+'='+str(patterns[w]) for w in words))
    print('stock-law 8192 x 80; 10240 and 850 are the author checks, reconstructed from loop counts:',len(poems)//128*2*80,(4+1)*3*len(slots)*3 + 4*2*len(slots)*5)
    return xs

def write(pt, value):
    f = Path(pt+'.working'); torch.save(value,f); f.rename(pt)
    log('ready',pt)

def replay(m,encoded,rng,b):
    # With a causal forward on each recorded trajectory, resample at each t
    # in precisely the registered RNG order. Equality for ALL t gives a full
    # autoregressive replay by induction; future tokens are masked in stock.
    z = encoded[b*128:(b+1)*128]
    pred = m.forward(z[:,:-1])
    pred[:,:,1] = -torch.inf
    draws = [torch.multinomial(torch.softmax(lp/0.85,dim=1),num_samples=1,generator=rng) for lp in pred.unbind(1)]
    return int((torch.cat(draws,1)!=z[:,1:]).sum())

def run_main(m,xs):
    # Sort all independently constructed prompts by length for full forward.
    # Read pre-愛, post-愛, post-object in a single triangular forward.
    shape=(len(subjs),len(slots),len(xs))
    mix = torch.empty((*shape,3,len(m.vocab)),dtype=torch.float64)
    base = torch.empty_like(mix)
    parts = torch.empty((*shape,2),dtype=torch.float64)
    prompts=[(m.encode(x+s+r+'愛'+obj[j]),(j,k,i)) for i,x in enumerate(xs) for j,s in enumerate(subjs) for k,r in enumerate(slots)]
    prompts.sort(key=lambda p:len(p[0]))
    worst=0.; ntok=0
    for lo in range(0,len(prompts),48):
        inp, loc = zip(*prompts[lo:lo+48]); count = len(inp)
        ntok+=sum(len(p) for p in inp)
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a in inp],batch_first=True,padding_value=0)
        batch=torch.arange(count).view(-1,1)
        steps=torch.tensor([len(a) for a in inp]).view(-1,1)-torch.tensor([3,2,1])
        kv={}; lp=m.forward(ids,cache=kv)[batch,steps]
        cp=kv['copy'][batch,steps]; del kv
        # Aggregate copy by token and remove it BEFORE masking/renormalizing.
        cp_vocab=torch.zeros_like(lp).scatter_add(2,ids[:,None,:].expand(-1,3,-1),cp)
        raw=lp.exp(); lexical=raw-cp_vocab
        assert lexical.min()>0 and cp_vocab[:,:,1].count_nonzero()==0
        worst=max(worst,float((raw.sum(-1)-1).abs().max()))
        loc=tuple(torch.tensor(c) for c in zip(*loc))
        den=1-raw[:,1,1]
        parts[loc] = torch.stack([cp_vocab[:,1,m.id['你']]/den,cp[:,1].sum(1)/den],1)
        lp[:,:,1]=-torch.inf
        mix[loc] = lp.softmax(-1)
        lexical[:,:,1]=0
        base[loc] = lexical/lexical.sum(-1,keepdim=True)
        if (lo//48+1)%64==0: log('full stock prompts',lo+count,'of',len(prompts))
    assert worst<1e-12 and torch.max(abs(mix.sum(-1)-1))<1e-12
    print('full forward readouts',len(prompts)*3,'actual input tokens',ntok,'max simplex error',worst)
    for a in [mix,base]: assert not a[...,1].count_nonzero()
    write('main.pt',(mix,base,parts,m.id))

def run_other(m,xs):
    # Extra verbs are independent of preregistered primary gates. Read all
    # 10 conditions, including bare for coverage, in non-cached calls again.
    bylength=sorted(range(len(xs)),key=lambda i:len(xs[i]))
    for verb in '疼忘記想見':
        result=torch.empty((2,10,len(xs),len(m.vocab)),dtype=torch.float64)
        for start in range(0,len(xs),4):
            jobs=[(a,b,i) for i in bylength[start:start+4] for a in [0,1] for b in range(10)]
            inp=[torch.tensor(m.encode(xs[i]+subjs[a]+slots[b]+verb)) for a,b,i in jobs]
            ids=torch.nn.utils.rnn.pad_sequence(inp,batch_first=True,padding_value=0)
            v=m.forward(ids)[torch.arange(len(inp)),torch.tensor([len(r)-1 for r in inp])]
            v[:,1]=-torch.inf
            result[tuple(torch.tensor(c) for c in zip(*jobs))]=v.softmax(-1)
        assert (result.sum(-1)-1).abs().max()<1e-12
        write(verb+'.pt', result)

@torch.inference_mode()
def main():
    log('D100-v independent full forward START')
    before=pin()
    assert before[str(W)]==expected
    source=(D/'output.txt').read_text()
    for name,stamp in before.items():
        print(name,stamp)
        if Path(name).name in ['model.safetensors','config.json','daughter.py','analyze.py','corpus.jsonl','panel.jsonl','contrasts.tsv','poem.txt','explore.py'] or name.endswith('/PREREG.md'):
            assert stamp in source
    assert (D/'PREREG.md').stat().st_mtime < (D/'analyze.py').stat().st_mtime < (D/'corpus.jsonl').stat().st_mtime
    assert source.count(before[str(W)])==2 and source.count(before[str(D/'PREREG.md')])==2
    print('author hash checks OK; mtime order consistent with preregistration; no claim of independent timestamping')
    m=load(threads=1)
    print(torch.__version__,torch.get_num_threads(),m.embed.device,m.embed.dtype,'nice',os.nice(0))
    assert torch.get_num_threads()==1 and str(m.embed.device)=='cpu' and m.embed.dtype==torch.float64
    test='不沒別也還又只真再愛疼忘記想見我你~\n。，知是能會要有走去離'
    assert 1 not in m.encode(test) and m.decode(m.encode(test))==test and m.id['＊']==1 and len(m.vocab)==384
    print('round trip PASS',test.replace('\n','⏎'))
    poems=[json.loads(z) for z in (D/'corpus.jsonl').open()]
    xs=panel(poems)
    encoded=torch.tensor([m.encode(p) for p in poems]); assert (encoded!=1).all()
    assert m.generate(text='~',n=80,seed=20261225,temperature=.85)==(D/'poem.txt').read_text()
    print('ritual poem exact, stock seed 20261225')
    g=torch.Generator().manual_seed(1001225)
    mismatches=replay(m,encoded,g,0)
    log('stock seeded replay first batch',128*80,'mismatches',mismatches)
    assert mismatches==0
    run_main(m,xs+['~'])
    assert sha(W)==expected
    log('weights after main',sha(W))
    run_other(m,xs)
    for b in range(1,len(poems)//128):
        mismatches+=replay(m,encoded,g,b)
        if (b+1)%8==0: log('stock replay draws',(b+1)*128*80,'mismatches',mismatches)
    assert mismatches==0
    assert before==pin()
    log('full stock-law replay PASS',encoded[:,1:].numel(),'draws; hashes unchanged including all sibling files; weights END',sha(W))

if __name__=='__main__':
    with open('forward.log','w',buffering=1) as out,contextlib.redirect_stdout(out): main()
