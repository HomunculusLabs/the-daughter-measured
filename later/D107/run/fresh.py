"""D107 first stage. From the run dir with 20261227/dpy fresh.py; then dpy analyze.py.
Import only the pinned short-page sampler and fixed phonetic labels from D15-repl.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, hashlib, gzip, time, datetime, contextlib
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
OLD = HERE.parent/'20261225-burn-D15-repl'
WEIGHTS = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
TABLE = HERE.parent/'20261224-wave2-D15'/'pinyin.tsv'
PR = HERE/'PREREG.md'
FILES = {PR:'21515d7966005afab11d5653ca517e9d529570f353f22bedc2c66b1ff492118f',
         WEIGHTS:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
         OLD/'sampler.py':'e0bc1fb1928bae892f683474da8a3bcc267a56f01ba3e1e88b131994f87238ad',
         OLD/'measures.py':'162b71892b12d759f14f276c4d9093b296167537de50eebc031331fce1f4056e',
         TABLE:'5a6cb1ba354017c251602adb167e820b626a2e15c5e1c64c1408162f1c8e509a'}
sys.path[0:0] = [str(HERE.parents[1]/'tools'),str(OLD)]
START, FIT, TEST, RITUAL = 1071227001,12288,32768,20261227
T0=time.monotonic()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def note(*s): print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),f'wall={time.monotonic()-T0:.2f}',*s,flush=True)
def check(stage):
    note(stage)
    for f,h in FILES.items():
        d=sha(f); print(stage,f.name,'sha256',d); assert d==h

def model():
    import torch
    torch.set_num_interop_threads(1); torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64); torch.set_grad_enabled(False)
    from common import load
    try: m=load(threads=1)
    except Exception as exc:
        print('blocked:',exc); raise
    print('CPU',m.embed.device,'threads',torch.get_num_threads(),'nice',os.getpriority(os.PRIO_PROCESS,0),'dtype',m.embed.dtype,'torch',torch.__version__)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    return m

def generate(m):
    import torch as t, sampler
    # Independent RNG per poem; trim completed poems from the attention buffers.
    # The cheap index scan on the generated string is cross-checked at analysis.
    V=m.vocab; N=FIT+TEST; dest=Path('prefixes.txt.gz')
    han={j for j,c in enumerate(V) if '\u4e00'<=c<='\u9fff'}
    br=set(m.encode('~。？！\n')); tilde=m.id['~']
    assert len(han)==376 and not han.intersection(br)
    checks=set([0,1,1997,4200,FIT-1,FIT,FIT+1000,FIT+3243,N//2,N-3,N-2,N-1]); verified=0
    nt=0; worst=0; tested=0
    note('D107 independent prefix seeds',START,'..',START+N-1,'bare ~ temperature 0.85 cap 80 id 1 masked; fit',FIT,'test',TEST)
    batch=256
    with gzip.GzipFile(str(dest),'wb',compresslevel=3,mtime=0) as out:
        for pos in range(0,N,batch):
            n=min(batch,N-pos); steps=sampler.Page(m,n)
            gen=[t.Generator().manual_seed(START+pos+j) for j in range(n)]
            ids=t.full((n,81),tilde,dtype=t.long)
            active=list(range(n)); hasline=[False]*n; hasword=[False]*n; length=[0]*n
            saved=[]; result=[None]*n
            for step in range(80):
                p=steps.step(ids[:,:step+1]); a=p.log(); a[:,1]=-t.inf; a=(a/.85).softmax(-1)
                if not pos: saved.append((active.copy(),p.clone()))
                y=t.cat([t.multinomial(row,1,generator=gen[j]) for j,row in zip(active,a.unbind(),strict=True)])
                ids[:,step+1]=y
                for j,c in zip(active,y.tolist(),strict=True):
                    if length[j]: continue
                    if c in han: hasword[j]=True
                    elif c in br:
                        if hasword[j]:
                            if hasline[j]: length[j]=step+2
                            hasline[j]=True; hasword[j]=False
                        if c==tilde: hasline[j]=False
                    if step==79: length[j]=81
                if step%4==3 or step==79:
                    keep=[r for r,j in enumerate(active) if not length[j]]
                    if len(keep)==len(active): continue
                    idx=t.tensor([r for r,j in enumerate(active) if length[j]],dtype=t.long)
                    if step==3: result=[None]*n
                    for r,seq in zip(idx.tolist(),ids[idx,:step+2].tolist(),strict=True):
                        j=active[r]; result[j]=m.decode(seq[:length[j]])
                    if not keep: break
                    take=t.tensor(keep); ids=ids.index_select(0,take)
                    active=[active[r] for r in keep]
                    for bank in (steps.keys,steps.vals,steps.lag):
                        for name,q in bank.items(): bank[name]=q.index_select(0,take)
            assert all(length) and all(result) and len(result)==n
            if not pos:
                for j in range(n):
                    # Check all raw steps, including after compaction, up to the exact stop.
                    r=m.forward(t.tensor([m.encode(result[j])[:-1]])).exp()[0]
                    inc=t.stack([u[js.index(j)] for js,u in saved[:length[j]-1]])
                    worst=max(worst,(r-inc).abs().max().item()); tested+=r.numel()
                note('GATE sampler vs stock raw max error',worst,'probabilities',tested); assert worst<1e-10
            for j,s in enumerate(result):
                assert s[0]=='~' and '＊' not in s and len(s)==length[j]
                if pos+j in checks:
                    stock=m.generate('~',80,temperature=.85,seed=START+pos+j)
                    assert stock.startswith(s); verified+=1
                nt+=len(s)-1
            out.write(sampler.as_bytes(result)); out.flush()
            if pos==0 or (pos+n)%2048==0 or pos+n==N: note('generated',pos+n,'of',N,'counted draws',nt)
    assert verified==len(checks)
    note('GATE stock generate exact prefix',verified,'of',len(checks),'seeds',[START+j for j in sorted(checks)])
    print('prefixes',N,'draws',nt,'mean',nt/N,'prefixes.txt.gz sha256',sha(dest))
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=RITUAL))
    print('ritual excluded seed',RITUAL,'sha256',sha(Path('poem.txt')))

if __name__=='__main__':
    with open('generate.log','w',buffering=1) as f, contextlib.redirect_stdout(f):
        check('pre-generation'); m=model(); generate(m); check('post-generation'); note('GENERATION PASS')
