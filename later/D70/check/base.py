"""Read-only inputs for D70-brief-v, no imports of D70 code."""
import sys, hashlib, gzip, json, re, time, os
from pathlib import Path
sys.dont_write_bytecode=True
sys.stdout.reconfigure(line_buffering=True)
lane=Path.cwd().parents[1]
sys.path.insert(0,str(lane))
from tools.common import load, Daughter, WDIR, ROOT
import torch as t
t.set_num_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
T0=time.monotonic()
D=lane/'runs/20261225-xmas-D70'
B=lane/'runs/20261225-burn-D70-brief'
D15=lane/'runs/20261224-wave2-D15'
D68=lane/'runs/20261225-xmas-D68'
F=Path.home()/'Projects/daughter-furnished'
S=Path(WDIR)
ref=json.loads((D/'result.json').read_text())
design=json.loads((D68/'design.json').read_text())
shas={'stock':'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90','fork':'87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def integrity(stage):
    for name,path in [('stock',S),('fork',F)]:
        f=path/'model.safetensors'; h=sha(f); print(stage,name,h,'mtime_ns',f.stat().st_mtime_ns)
        assert h==shas[name] and ref['mtime'][name]==f.stat().st_mtime_ns
integrity('before')
assert sha(S/'config.json')==sha(F/'config.json') and sha(Path(ROOT)/'daughter.py')==sha(F/'daughter.py')
ms=load(threads=1); mf=Daughter.load(str(F))
assert t.get_num_threads()==1 and ms.W['bias'].device.type=='cpu'
V=ms.vocab; I=ms.id
assert V==mf.vocab and ms.W.keys()==mf.W.keys()
W=ms.W
assert [k for k in W if not t.equal(W[k].view(t.int64),mf.W[k].view(t.int64))]==['bias']
delta=mf.W['bias']-W['bias']; assert t.equal(delta,delta[:1].expand_as(delta))
edit=(delta[0]!=0).nonzero().flatten().tolist(); edited={V[i] for i in edit}
assert len(edit)==16 and len(W)==31 and (delta[:,edit]>0).all()
assert all(x['id']==I[x['char']] and x['new']==float(mf.W['bias'][0,x['id']]) and x['old']==float(W['bias'][0,x['id']]) for x in design['edit'])
assert set(edit)=={x['id'] for x in design['edit']}
inline=[I[ch] for ch in design['inline']]; assert len(set(inline))==324 and set(edit).isdisjoint(inline)
print('daughter.py/config identical;',len(W)-1,'of',len(W),'tensors identical;',len(V)-len(edit),'of',len(V),'bias columns identical. D68',len(edit),'positive edits:',ms.decode(edit))
chars=[i for i,x in enumerate(V) if x not in '~＊。，？！\n ']; assert len(chars)==376
rhy=t.full((len(V),),-1,dtype=t.int64)
for line in (D15/'sheet.tsv').read_text().splitlines():
    if line.startswith('#'):continue
    parts=line.split('\t'); c=parts[0]
    if c not in I or I[c] not in chars: continue
    r=[int(item.split(':')[0]) for item in parts[3].split() if int(item.split(':')[0])<115 and float(item.split(':')[1])==1]
    assert len(r)==1 or c in '兒而耳二'; rhy[I[c]]=r[0] if r else 115
assert (rhy[chars]>=96).all()
def texts(name,arm='stock'):
    file=D/(name+'-'+arm+'.jsonl.gz')
    meta=next(x for x in (D/'output-stage1.txt').read_text().splitlines() if x.startswith(file.name+':'))
    assert sha(file)==meta.split()[-1]
    with gzip.open(file,'rt') as f:
        data=[json.loads(l) for l in f]
    if 'anchor' not in name:
        n=20000 if name=='main' else 10000
        assert [x['seed'] for x in data]==list(range(70000001,70000001+n))
    assert all(x['label'].startswith(arm+' ') and x['pointer']==('off' if 'off' in name else 'on') and len(x['text'])==81 and x['text'][0]=='~' and '＊' not in x['text'] for x in data)
    return {x['seed']:x['text'] for x in data}
def encode(xs):return t.tensor([[I[ch] for ch in s] for s in xs],dtype=t.int64)
def stamp(*args):print('elapsed',round(time.monotonic()-T0,1),*args)
