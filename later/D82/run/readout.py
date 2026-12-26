"""Optional dpy readout.py, following dpy analyze.py. Descriptive readout cuts, no new verdict."""
import sys,gzip,itertools,hashlib,warnings
from pathlib import Path
sys.dont_write_bytecode=True
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.common import load,WDIR
from daughter import rms_norm
import torch
torch.set_grad_enabled(False)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
wpath=Path(WDIR)/'model.safetensors'
text=Path('output.txt').read_text()
assert 'PASS: all arithmetic checks' in text and sha('corpus-stock.txt.gz') in text
assert sha(wpath)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
m=load(threads=1); W=m.W
with gzip.open('corpus-stock.txt.gz','rt',encoding='utf8') as f:
    x=torch.tensor([m.encode(s.rstrip('\n').replace('⏎','\n'))[:-1] for s in itertools.islice(f,512)])
assert x.shape==(512,80)
records=[]
records.append('EXPLORATORY OUTPUT ROW CUTS | 512 stock poems | T=0.85 vocab-only | D15/D29 name tag 48; compare 28, 90, 46, sound.')
records.append('readout.py '+sha(__file__)+' weights before '+sha(wpath))
# Observe the native state at the pointer-query call; no scores modified.
score=m._scores; states=[]
def observe(h,n,i):
    if n=='pointer': states.append(h)
    return score(h,n,i)
m._scores=observe
err=0.
for ids in x.split(32):
    cache={}; p=m.forward(ids,cache).exp()
    pure=p-torch.zeros_like(p).scatter_add_(2,ids[:,None,:].expand(-1,80,-1),cache['copy'])
    rec=(states[-1]@m.unembed.T+W['bias'][:80]).softmax(-1)
    err=max(err,(pure/pure.sum(-1,keepdim=True)-rec).abs().max().item())
assert err<1e-9
records.append(f'vocabulary reconstructed from stock less copy: max abs {err:.3g}')
h=torch.cat(states)
for pair in ('的名','名字'):
    a,b=m.encode(pair); v=h[x==a]; single=rms_norm(m.embed[a:a+1])
    def prob(z,un):
        logit=z @ un.T + W['bias'][0]; logit[:,1]=-torch.inf
        return (logit/.85).softmax(-1)[:,b].mean().item()
    p=prob(v,m.unembed); direct=prob(single,m.unembed)
    assert f'{pair[0]}→{pair[1]} lookup_full_full {direct:.6f}' in text
    records.append(f'{pair} n={len(v)} intact p={p:.6f} direct={direct:.6f}')
    for tag,rows in [('row28',[28]),('row46',[46]),('row48',[48]),('row90',[90]),('sound',list(range(96,128))),('allTags',list(range(96))),('allTable',list(range(128)))]:
        un=m.unembed-(W['output.meaning'][:,rows] @ W['descriptors'][rows]).T
        q=prob(v,un); qd=prob(single,un)
        records.append(f'{pair} drop output {tag} p={q:.6f} loss={1-q/p:.6f} direct={qd:.6f} direct_loss={1-qd/direct:.6f}')
records.append('readout check PASS weights after '+sha(wpath))
assert sha(wpath) in text
s='\n'.join(records)
if 'EXPLORATORY OUTPUT ROW CUTS' in text: assert s in text
else:
    with open('output.txt','a',encoding='utf8') as f: print('\n'+s,file=f)
print(s)
