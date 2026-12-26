"""Canonical generation, one seed at a time; independent of either experiment's sampler."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, time, json, os
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch
torch.set_num_threads(1)
torch.set_grad_enabled(False)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path('../20261225-xmas-D63')
src=base.joinpath('output.txt').read_text()
weights=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('D63-brief-v canonical stock rerun | own prereg',digest('PREREG.md'),flush=True)
print('start weights',digest(weights),'nice',os.nice(0),'threads',torch.get_num_threads(),flush=True)
assert digest(weights)==expected and torch.get_num_threads()==1 and os.nice(0)>=15
m=load(threads=1)
assert m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
t0=time.monotonic()
poems=[]
print('Canonical Daughter.generate ~ n=80 temp=0.85 seeds 50001..50400, no batched sampler',flush=True)
for seed in range(50001,50401):
    ids=m.encode(m.generate('~',80,temperature=0.85,seed=seed))
    assert ids[0]==0 and len(ids)==81 and 1 not in ids
    poems.append(ids)
    if len(poems)%100==0:print('generated',len(poems),'seconds',round(time.monotonic()-t0,1),flush=True)
key=hashlib.sha256(','.join(str(i) for poem in poems for i in poem).encode('ascii')).hexdigest()
print('corpus_ids_sha256',key,'matches D63:',key in src,flush=True)
assert key in src
assert (base/'poem.txt').read_text().rstrip('\n')==m.generate('~',80,temperature=0.85,seed=20261225).rstrip('\n')
print('Ritual seed=20261225 matches stock (terminal newline excluded).')
Path('ids.json').write_text(json.dumps(poems,separators=(',',':'))+'\n')
print('end weights',digest(weights))
assert digest(weights)==expected
print('GENERATION PASS')
