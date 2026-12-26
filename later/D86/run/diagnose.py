# D86: locate the range check failure before any behavioral comparison.
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib
P=Path.cwd()
os.environ['TMPDIR']=str(P)
os.environ['XDG_CACHE_HOME']=str(P)
sys.path.insert(0,str(P.parent.parent/'tools'))
from common import load,WDIR,torch
path=Path(WDIR)/'model.safetensors'
h=lambda:hashlib.sha256(path.read_bytes()).hexdigest()
print('start',h())
m=load(threads=1)
for k,w in m.W.items():
    z=w.half().float(); bad=~z.isfinite()
    if bad.any() or k.startswith('position.'):
        mask=torch.ones_like(w,dtype=torch.bool).tril()
        print(k,'min',w.min().item(),'max',w.max().item(),'nonfinite half',int(bad.sum()),'values',w[bad].unique()[:10].tolist(),'causal nonfinite',int((bad&mask).sum()),'tril min',w[mask].min().item(),'tril max',w[mask].max().item(),'nonzero_tril',int(w[mask].count_nonzero()),'n_causal',int(mask.sum()))
        print('nonfinite coords',bad.nonzero()[:8].tolist())
print('end',h())
