"""D159. In this directory run the specified dpy analyze.py (all) or ordered stages:
  dpy analyze.py premise
  dpy analyze.py search
  dpy analyze.py sample
  dpy analyze.py stats
The script tees to output.txt itself. Unmodified local stock port, no installs.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import ast, datetime, hashlib, json, math, os, re, time, warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
sys.path.insert(0,str(HERE.parent.parent/'tools'))
from common import load, WDIR
import torch as t
START=time.monotonic()
OLD=HERE.parent/'20261225-burn-D52-repl.cut1'
PRE='42a755c7f732043f173d6cfc42789c5eaf5456b31a07edc192193aec55f18852'
STOCK='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WFILE=Path(WDIR)/'model.safetensors'
TEMP=0.85
T=80
K=200

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*a): print(f'[{time.monotonic()-START:.1f}s]',*a,flush=True)
def guards(stage):
    for p,exp in ((WFILE,STOCK),(Path('PREREG.md'),PRE)):
        h=sha(p); log(stage,'sha256',p.name,h); assert h==exp

class Tee:
    def __init__(self,dst): self.out=sys.stdout; self.dst=dst
    def write(self,s): self.out.write(s); self.dst.write(s); return len(s)
    def flush(self): self.out.flush(); self.dst.flush()

def gold(logp,k):
    # independent reference: stable fully sorted order plus a boundary-tie check
    lp=logp.clone(); lp[...,1]=-t.inf
    if k:
        v=lp.sort(dim=-1,descending=True,stable=True).values
        threshold=v[...,k:k+1]
        lp.masked_fill_(lp<=threshold,-t.inf)
    return (lp/TEMP).softmax(-1)

def witness(m,text,name,expected=None):
    assert text[0]=='~' and text.endswith('貓') and '貓' not in text[:-1]
    ids=m.encode(text); assert 1 not in ids and m.decode(ids)==text and 1<=len(ids)-1<=T
    raw=t.stack([m.forward(t.tensor([ids[:i]]))[0,-1] for i in range(1,len(ids))])
    lp=raw.clone(); lp[:,1]=-t.inf
    tgt=t.tensor(ids[1:])[:,None]
    chosen=lp.gather(1,tgt)
    ranks=(lp>=chosen).sum(1).tolist(); k=max(ranks)
    if expected is not None: assert ranks==expected,(ranks,expected)
    log('STOCK prefix-by-prefix',name,repr(text),'draws',len(ranks),'ranks',ranks,'k',k,'max_ancestor',max(ranks[:-1],default=0),'cat_rank',ranks[-1],'raw_cat_rank',int((raw[-1]>=chosen[-1]).sum()),'largest_tie',int((lp==chosen).sum(1).max()))
    probs={}
    for j in sorted(set([k,200])):
        pp=gold(raw,j).gather(1,tgt).flatten()
        assert pp.min()>0
        probs[j]=float(pp.prod())
        log('path',name,'top',j,'product',f'{probs[j]:.12g}','log10',f'{pp.log10().sum().item():.7f}','last_q',f'{pp[-1].item():.12g}')
        if j==k and 'prior' not in name: print('  per-draw probabilities', ' '.join(f'{p:.10g}' for p in pp.tolist()))
    if k>1:
        miss=(gold(raw,k-1).gather(1,tgt).flatten()==0).nonzero().flatten()+1
        assert miss.tolist()==[i+1 for i,v in enumerate(ranks) if v==k]
        print('  at k-1 =',k-1,'unsupported draws',miss.tolist(),repr(''.join(text[i] for i in miss.tolist())))
    return k,probs,ranks

def premise(m):
    log('D159 EIM-1 premise first: 20261225-burn-D52-repl.cut1 limited audit (also reported by 20261225-burn-D52-repl)')
    for name in ('output.txt','fresh_trace.pt'): print('archive',name,'sha256',sha(OLD/name))
    trace=t.load(OLD/'fresh_trace.pt',map_location='cpu',weights_only=True)
    assert trace['tokens']=='貓幸'
    ids=trace['ids'].long(); at=((ids[:,:-1]==m.id['貓']).cumsum(-1)==0)
    assert t.equal(at,trace['at_risk'][:,:,0]); assert ids.size(1)==T+1
    rare=at & (trace['allowed_rank'][:,:,0]<=K)
    locations=[(trace['first_seed']+i,j+1) for i,j in rare.nonzero().tolist()]
    print('trace poems',len(ids),'at risk',at.sum().item(),'top-200 visits (archived rank)',len(locations),'locations',locations)
    logtext=(OLD/'output.txt').read_text()
    old={int(s):ast.literal_eval(r) for s,r in re.findall(r'^seed (\d+) path worst \d+ before final \d+ ranks (\[.+?\])$',logtext,re.M)}
    assert len(locations)==len(old)==5 and {s for s,d in locations}==set(old)
    ks=[]; hits=0
    for seed,d in locations:
        poem=m.generate('~',T,temperature=TEMP,seed=seed)
        assert m.encode(poem)==ids[seed-trace['first_seed']].tolist()
        prefix=poem[:d]
        assert f'seed {seed} draw {d} prefix {prefix!r} ' in logtext and f'wrote {poem[d]!r}' in next(s for s in logtext.splitlines() if s.startswith(f'seed {seed} draw {d} prefix '))
        print('seed',seed,'draw',d,'actual',repr(poem[d]),'stock.generate entire row matched')
        k,_,r=witness(m,prefix+'貓','prior-'+str(seed),old[seed]); ks.append(k); hits+=poem[d]=='貓'
    assert min(ks)==191 and max(ks)<=K
    log('PREMISE PASS 5/5; worst ranks',ks,'best',min(ks),'actual 貓 at these draws',hits,'no draft rate adopted')
    Path('prior.json').write_text(json.dumps(dict(ks=ks,pre=PRE)))

@t.inference_mode()
def run(stages):
    t.set_num_threads(1)
    for stage in stages:
        log('D159',stage,datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),'CPU','T',TEMP,'draws',T,'top-200 vs full')
        guards('START')
        src=['analyze.py']+{'premise':[], 'search':['reader.py','optimize.py'],'sample':['reader.py','sampling.py'],'stats':['summary.py']}[stage]
        for p in src: print('source',p,'sha256',sha(p))
        m=load(threads=1)
        assert m.id['~']==0 and m.id['＊']==1 and m.embed.dtype==t.float64 and len(m.vocab)==384
        print('stock',m.embed.dtype,'chars',len(m.vocab),'unmasked count',len(m.vocab)-1)
        if stage=='premise': premise(m)
        else:
            assert json.loads(Path('prior.json').read_text())['pre']==PRE
            if stage=='search':
                from optimize import search
                search(m)
            if stage=='sample':
                from sampling import simulate
                simulate(m)
            if stage=='stats':
                from summary import report
                report(m)
                poem=m.generate('~',T,temperature=TEMP,seed=20261227)
                Path('poem.txt').write_text(poem+'\n')
                log('outside panels stock.generate ritual seed 20261227 poem.txt sha256',sha('poem.txt'))
        guards('END')
        log(stage,'complete')

if __name__=='__main__':
    sys.modules['analyze']=sys.modules[__name__]
    stages=sys.argv[1:] or ['premise','search','sample','stats']
    original=sys.stdout
    with open('output.txt','w' if stages[0]=='premise' else 'a',buffering=1) as stream:
        sys.stdout=Tee(stream)
        try: run(stages)
        finally: sys.stdout=original
