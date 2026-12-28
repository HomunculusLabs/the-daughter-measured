"""Literal generation for the D124 audit; cwd must be the verifier's own run."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, time, os, json
from datetime import datetime
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D124-v'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR, ROOT
import torch
src=here.with_name('20261227-burn-D124')
weights=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
    begin=time.monotonic()
    print('D124-v stock replay',datetime.now().astimezone().isoformat(),'torch',torch.__version__, 'nice',os.nice(0),flush=True)
    print('Verifier registration',digest('PREREG.md'),'weights pre',digest(weights),flush=True)
    assert digest(weights)==expected
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    print('device',m.embed.device,'precision',m.embed.dtype,'threads',torch.get_num_threads(),'source',digest(Path(ROOT)/'daughter.py'),flush=True)
    ritual=m.generate('~',80,temperature=.85,seed=20261227)
    assert ritual.encode()==(src/'poem.txt').read_bytes()
    Path('poem.txt').write_bytes(ritual.encode())
    print('Ritual stock seed 20261227 80 draws at 0.85: byte match',digest('poem.txt'),flush=True)
    with open('stock.jsonl','w',encoding='utf8') as w:
        for seed in range(124270001,124270905):
            text=m.generate('~',79,temperature=.85,seed=seed)
            assert len(text)==80 and text[0]=='~' and '＊' not in text
            print(json.dumps([seed,text],ensure_ascii=False),file=w)
            if seed%200==0:
                print('generated through',seed,'elapsed s',round(time.monotonic()-begin,2),flush=True)
    print('Stock 79 draws at 0.85, seeds 124270001..124270904, file sha256',digest('stock.jsonl'))
    print('Post-generation weights',digest(weights),'elapsed s',round(time.monotonic()-begin,2))
    assert digest(weights)==expected
