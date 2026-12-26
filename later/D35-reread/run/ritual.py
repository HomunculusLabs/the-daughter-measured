import sys, hashlib
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, poem, WDIR
import torch
assert Path('all.lock').exists()
p=Path(WDIR)/'model.safetensors'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
with torch.inference_mode():
    m=load(threads=1)
    assert torch.get_num_threads()==1
    text=poem(m,seed=20261225,prompt='~',n=80,temperature=0.85)
    assert len(text)>0
    Path('poem.txt').write_text(text+'\n')
    print('Ritual only; no stimulus generated. Seed 20261225',hashlib.sha256(Path('poem.txt').read_bytes()).hexdigest())
