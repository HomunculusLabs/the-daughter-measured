"""D103-v: independently regenerate all pages via stock sampler. Run via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, hashlib, json, time
from collections import Counter
ROOT=Path.cwd()
assert ROOT.name=='20261227-burn-D103-v'
RUN=ROOT.with_name('20261227-burn-D103')
sys.path.insert(0,str(ROOT.parents[1]/'tools'))
from common import load, WDIR
import torch as th
import daughter
W=Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pins():
    for p,h in [(W,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),(RUN/'PREREG.md','655be588fbccd81d3bfadc444bbd2085f12b879552e5740fa48d93ae82aef149'),(ROOT/'PREREG.md','bb55f872db7bb3d92d05d25e6058ca9b74668185e29018f316e85f17cda51fa5')]:
        print(p.parent.name,p.name,'sha256',sha(p)); assert sha(p)==h

def getmodel():
    th.set_num_interop_threads(1)
    m=load(threads=1)
    print('torch',th.__version__,m.embed.dtype,m.embed.device,'threads',th.get_num_threads(),'interop',th.get_num_interop_threads(),'nice',os.nice(0))
    assert m.embed.dtype==th.float64 and m.embed.device.type=='cpu' and th.get_num_threads()==th.get_num_interop_threads()==1 and os.nice(0)>=15
    return m

def pages():
    return list(map(json.loads,(RUN/'fresh.jsonl').read_text().splitlines()))

def main():
    start=time.monotonic(); pins()
    src=(RUN/'output.txt').read_text()
    assert (RUN/'sample.txt').read_text() in src
    for p in [W,Path(WDIR)/'config.json',Path(daughter.__file__)]+[RUN/f for f in ['PREREG.md','sample.py','analyze.py','fresh.jsonl','poem.txt','blocks.tsv','tokens.tsv','patch_terms.tsv','explain.py','POSTHOC.md']]:
        digest=sha(p); print('study pin matches',p.name,digest); assert digest in src
    orig=src.split('\n\nEXPLORATORY EXTENSION')[0]+'\n'
    digest=hashlib.sha256(orig.encode()).hexdigest()
    print('primary output through registered verdict SHA',digest)
    assert digest in src and digest in (RUN/'POSTHOC.md').read_text()
    m=getmodel(); items=pages(); first=1032719001; last=1032719480
    assert [p['seed'] for p in items]==list(range(first,last+1))
    assert first>737102800>100 and len(items)==480
    print('D103 stock sampler replay',first,'..',last,'temperature',0.85,'~ +',80,'no overlap with D07-repl 1..100 / 737102501..737102800')
    c=Counter(); distinct=set()
    for i,p in enumerate(items,1):
        t=p['text']; assert set(p)=={'seed','text'} and t.startswith('~') and len(t)==81 and 1 not in m.encode(t) and m.decode(m.encode(t))==t
        c.update(t); distinct.add(t)
        assert t==m.generate('~',n=80,temperature=0.85,seed=p['seed']),p['seed']
        if i%80==0: print('matched',i,'elapsed',round(time.monotonic()-start,2),flush=True)
    print('JSONL matched',len(items),'of',len(items),'unique texts',len(distinct),'positions',c.total(),'stops',c['。'],'most frequent',c.most_common(10))
    poem=m.generate('~',n=80,temperature=0.85,seed=20261227)+'\n'
    assert poem==(RUN/'poem.txt').read_text()
    (ROOT/'poem.txt').write_text(poem)
    print('Outside-sample poem.txt ritual 20261227 exact',sha(ROOT/'poem.txt'))
    pins(); print('REPLAY PASS')
if __name__=='__main__':
    with open(ROOT/'replay.txt','w',buffering=1) as out:
        sys.stdout=out
        main()
