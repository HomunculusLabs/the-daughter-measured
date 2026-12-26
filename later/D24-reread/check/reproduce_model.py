"""dpy reproduce_model.py: independent arm provenance. Reads no study key, labels or votes."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json, hashlib, time
from collections import Counter

HERE = Path.cwd()
assert Path(__file__).resolve().parent == HERE and HERE.name=='20261225-burn-D24-reread-v' and __debug__
D = HERE.parent/'20261224-wave3-D24'
R = HERE.parent/'20261225-burn-D24-reread'
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import load, WDIR
import torch

def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(p.read_bytes())

def replay():
    wfile=Path(WDIR)/'model.safetensors'
    record=[]
    def log(*words):
        s=' '.join(str(w) for w in words)
        record.append(s)
        print(s,flush=True)
    log('20261225-burn-D24-reread-v | model provenance. Model start',digest(wfile))
    assert digest(wfile)==expected
    a=(D/'sheet1.txt').read_text().splitlines()
    assert len(a)==720
    texts=[line[4:] for n,line in enumerate(a) if n%4 in (1,2)]
    assert len(texts)==len(set(texts))==360
    pool={t:divmod(i,2) for i,t in enumerate(texts)}
    model=load(threads=1)
    log('CPU threads',torch.get_num_threads(),'device',model.embed.device,'torch',torch.__version__)
    assert torch.get_num_threads()==1 and model.embed.device.type=='cpu'
    # Preserve stock generate/forward. In a shallow instance copy set ONLY pointer
    # logits to -inf before the combined softmax (no subtraction or weight edits).
    from copy import copy
    cut=copy(model)
    def scores(x,name,index):
        if name!='pointer': return model._scores(x,name,index)
        b,t,d=x.shape
        return x.new_full((b,t,t),-torch.inf)
    cut._scores=scores
    x=torch.tensor([model.encode('~我愛你。我愛你。')])
    c={}; p={}
    model.forward(x,c); cut.forward(x,p)
    assert c['copy'].sum().item()>0 and not p['copy'].any()
    for k in c.keys()-{'copy'}: assert torch.equal(c[k],p[k])
    log('Pointer-off control: prior activations identical, stock copy positive, OFF copy exactly zero.')
    sample=[240001,240120,240121,240180]
    seeds=sample+[s for s in range(240001,240181) if s not in sample]
    result={}; counts=Counter(); matched_idx={}
    for k,seed in enumerate(seeds,1):
        arm2,temp=('ON',0.85) if seed<=240120 else ('HOT',1.0)
        for arm,m,temperature in [('OFF',cut,0.85),(arm2,model,temp)]:
            s=m.generate('~',80,temperature=temperature,seed=seed).replace('\n','⏎')
            assert s in pool,(seed,arm,'text mismatch')
            pair,side=pool[s]
            assert matched_idx.setdefault(pair,seed)==seed
            h=sha(s.encode())
            assert h not in result
            result[h]=[seed,arm,pair+1,side]
            counts[arm]+=1
            if seed in sample: log('endpoint',seed,arm,'temp',temperature,'archive pair',pair+1,'side',side,'PASS')
        if k%60==0: log('complete seed pairs',k)
    assert len(result)==360 and len(set(matched_idx.values()))==len(matched_idx)==180
    assert counts=={'OFF':180,'ON':120,'HOT':60}
    log('Regenerated from clean model by full-text equality (unique): 360/360 | OFF 180/180 ON 120/120 HOT 60/60 | seeds 240001–240120 matched 0.85; 240121–240180 foils OFF 0.85 vs HOT 1.0, bare ~ + 80.')
    poem=model.generate('~',80,temperature=0.85,seed=20261225)+'\n'
    assert poem==(R/'poem.txt').read_text()
    log('Separate ritual 20261225 matches',sha(poem.encode()))
    log('Model end',digest(wfile))
    assert digest(wfile)==expected
    dest=HERE/'provenance.json'
    dest.write_text(json.dumps(result,sort_keys=True,indent=1)+'\n')
    (HERE/'poem.txt').write_text(poem)
    log('provenance.json',digest(dest))
    (HERE/'model-check.txt').write_text('\n'.join(record)+'\n')

if __name__=='__main__':
    with torch.no_grad(): replay()
