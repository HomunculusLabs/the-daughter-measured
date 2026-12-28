"""D177 stage 1. Run dispatcher/dpy sample.py
from this run directory, followed by dpy analyze.py and dpy stats.py. Sampling scheme
adapted from D107 fresh.py; no model parameter changes; saved texts are trimmed prefixes.
"""
import sys
sys.dont_write_bytecode=True
import os, datetime, hashlib, gzip, contextlib, traceback, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
TOOLS=HERE.parents[1]/'tools'
OLD=HERE.parent/'20261225-burn-D15-repl'
D107=HERE.parent/'20261227-burn-D107'
TABLE=HERE.parent/'20261224-wave2-D15/pinyin.tsv'
PROJ=Path('~/Projects/daughter-eim1')
W=PROJ/'weights/daughter-eim1/model.safetensors'
PINS={W:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      Path('PREREG.md'):'6c99017bdea0a8dbba3f43ff9cb89446c763f77bbec2b8a95f6d52d6c24a3f0c',
      OLD/'sampler.py':'e0bc1fb1928bae892f683474da8a3bcc267a56f01ba3e1e88b131994f87238ad',
      OLD/'measures.py':'162b71892b12d759f14f276c4d9093b296167537de50eebc031331fce1f4056e',
      OLD/'fresh.txt.gz':'48a27de6123d9a57c804cacef04f1bf690e46aea5e21bc0685f5b32d131a016a',
      TABLE:'5a6cb1ba354017c251602adb167e820b626a2e15c5e1c64c1408162f1c8e509a',
      PROJ/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
      TOOLS/'common.py':'99b8ab5645c1c93a8c4d10b030f6e2fb8fce088603328debcd12e6d91d8e6cc5',
      D107/'prefixes.txt.gz':'d86fe19ed4001f66ba1500d7266961ebbf12a427300546843cd0036b1ec35f97',
      D107/'fit.tsv.gz':'e62bbead5fecac7637f9ab88942d8fcb0b20849d47dc6f83088600a67e3be039',
      D107/'test.tsv.gz':'93bd397382a51ec50459af3a506cf9b1966e29e850c7cae970dda99e609bbf44'}
sys.path[:0]=[str(TOOLS),str(OLD)]
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
START,FIT,TEST=1771227001,12288,32768
T0=time.monotonic()
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def stamp(*s): print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),f'stage_seconds={time.monotonic()-T0:.2f}',*s,flush=True)
def check(name):
    stamp(name)
    for p,h in PINS.items():
        got=sha(p); print(name,('D107/' if p.parent==D107 else '')+p.name,'sha256',got); assert got==h,p
    print(name,'sample.py sha256',sha('sample.py'))
def model():
    try:
        from common import load
        m=load(threads=1)
    except Exception as e:
        print('blocked:',e); raise
    print('torch',t.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'nice',os.getpriority(os.PRIO_PROCESS,0),'threads',t.get_num_threads())
    assert m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and t.get_num_threads()==1
    return m

def texts(path):
    with gzip.open(path,'rt',encoding='utf-8') as f: return [s.removesuffix('\n').replace('⏎','\n') for s in f]

def sample():
    check('pre-generation'); m=model(); import sampler
    N=FIT+TEST; dest=Path('prefixes.txt.gz')
    han={k for k,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff'}; br=set(m.encode('~。？！\n')); reset=m.id['~']
    assert len(han)==376 and not han & br
    spot={0,55,177,2067,FIT-1,FIT,FIT+1,FIT+732,N//2,N-602,N-2,N-1}; matched=[]; ndraw=0
    stamp('D177 fresh seeds',START,'through',START+N-1,'poems',N,'fit',FIT,'test',TEST,'bare ~, temperature 0.85, up to 80 draws, id 1 suppressed')
    with gzip.GzipFile(str(dest),'wb',compresslevel=3,mtime=0) as out:
        for base in range(0,N,256):
            n=min(256,N-base); decoder=sampler.Page(m,n); rng=[t.Generator().manual_seed(START+base+j) for j in range(n)]
            ids=t.full((n,81),reset,dtype=t.long); active=list(range(n)); word=[False]*n; line=[False]*n; done=[0]*n; seq=[None]*n; saved=[]
            for pos in range(80):
                p=decoder.step(ids[:,:pos+1]); lp=p.log(); lp[:,1]=-t.inf
                if base==0: saved.append((active.copy(),p.clone()))
                nxt=t.cat([t.multinomial(row,1,generator=rng[j]) for j,row in zip(active,(lp/.85).softmax(1).unbind(),strict=True)])
                ids[:,pos+1]=nxt
                for j,c in zip(active,nxt.tolist(),strict=True):
                    if done[j]: continue
                    if c in han: word[j]=True
                    if c in br:
                        if word[j]:
                            if line[j]: done[j]=pos+2
                            line[j]=True; word[j]=False
                        if c==reset: line[j]=False
                    if pos==79: done[j]=81
                if pos%4!=3: continue
                keep=[]
                for row,j in enumerate(active):
                    if done[j]: seq[j]=m.decode(ids[row,:done[j]].tolist())
                    else: keep.append(row)
                if not keep: break
                if len(keep)==len(active): continue
                active=[active[k] for k in keep]; take=t.tensor(keep); ids=ids.index_select(0,take)
                for bank in [decoder.keys,decoder.vals,decoder.lag]:
                    for nm,v in bank.items(): bank[nm]=v.index_select(0,take)
            assert all(seq)
            if base==0:
                worst=0; total=0
                for j,s in enumerate(seq):
                    truth=m.forward(t.tensor([m.encode(s)[:-1]])).exp()[0]
                    fast=t.stack([z[order.index(j)] for order,z in saved[:len(s)-1]])
                    worst=max(worst,float((truth-fast).abs().max())); total+=truth.numel()
                print('GATE sampler vs stock n-probs',total,'max_abs',worst); assert worst<1e-10
            for j,s in enumerate(seq):
                assert s[0]=='~' and len(s)==done[j] and '＊' not in s
                ndraw+=len(s)-1
                if base+j in spot:
                    assert m.generate('~',80,temperature=.85,seed=START+base+j).startswith(s)
                    matched.append(START+base+j)
            out.write(sampler.as_bytes(seq))
            if (base+n)%4096==0: stamp('generated',base+n,'retained draws',ndraw)
    assert len(matched)==len(spot)
    print('GATE stock generate exact prefixes',len(matched),'of',len(spot),matched)
    print('prefixes.txt.gz sha256',sha(dest),'draws',ndraw)
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227))
    print('ritual excluded seed 20261227 poem.txt sha256',sha('poem.txt'))
    check('post-generation'); stamp('GENERATION PASS')
if __name__=='__main__':
    with open('generate.log','w',buffering=1) as log, contextlib.redirect_stdout(log):
        try: sample()
        except BaseException: traceback.print_exc(file=log); raise
