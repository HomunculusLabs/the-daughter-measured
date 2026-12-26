"""Rerun the archived non-writing generator and reader gates only.
Measurements in rerun.py use none of these implementations.
"""
import sys, os, json, importlib.util, hashlib
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load,WDIR
import torch
stock=Path(WDIR)/'model.safetensors'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
key=sha(stock)
assert key=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('D63 G4 direct check (archived class only) pre',key)
folder=Path('../20261225-xmas-D63')
path=folder/'analyze.py'
assert sha(path)=='7938412c2d7f44b5a7a49a34fceb138d3c143448e639cdbb0575b21c8a47fc9f'
module=importlib.util.spec_from_file_location('archived_d63',str(path))
run=importlib.util.module_from_spec(module)
module.loader.exec_module(run)
canon=load(threads=1)
assert torch.get_num_threads()==1 and os.nice(0)>=15
cfg=json.loads((Path(WDIR)/'config.json').read_text())
rebuilt=run.CleanDaughter(canon.W,cfg)
seeds=[1,2,3,*range(50001,50006)]
expected=torch.tensor([canon.encode(canon.generate('~',80,temperature=0.85,seed=s)) for s in seeds])
observed=rebuilt.generate_batch(seeds)
n=int((observed==expected).all(1).sum())
cache={}; lp=canon.forward(expected[:,:-1],cache)
replica=rebuilt.forward_full(expected[:,:-1]);e_lp=float((lp-replica['log_probs']).abs().max());e_cp=float((cache['copy']-replica['copy']).abs().max())
stripped=run.make_variant(canon.W,cfg,slice(96,128))
changed=int((stripped.generate_batch(seeds[:3])!=expected[:3]).any(1).sum())
print(f'D63 probe matches {n}/{len(seeds)} | forward error {e_lp:.2e}, copy error {e_cp:.2e}, strip different {changed}/3')
assert n==8 and e_lp<=1e-12 and e_cp<=1e-12 and changed>0
source_hash=sha(folder/'PREREG.md')
assert sha(stock)==key and source_hash in (folder/'output.txt').read_text()
print('post',sha(stock),'archived prereg',source_hash)
print('ARCHIVED GATE CHECK PASS')
