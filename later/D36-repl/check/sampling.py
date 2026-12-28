"""Replay worker sampler in the verifier directory (the sole output is local fresh.txt.gz).
Check D19 T1* using stock forward on every archived prefix and a generator per poem.
Independent fresh uniform replay already checked in audit.py.
"""
import sys
sys.dont_write_bytecode=True
import warnings, gzip, os
from pathlib import Path
from hashlib import sha256
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
here=Path.cwd();assert here.name=='20261225-burn-D36-repl-v'
root=here.parent;rep=root/'20261225-burn-D36-repl';archive=root/'20261224-wave3-D19'
sys.path.insert(0,str(here.parents[1]));from tools.common import load, WDIR
import torch
m=load(threads=1);assert os.nice(0)>=15 and torch.get_num_threads()==1
mp=Path(WDIR)/'model.safetensors';before=sha256(mp.read_bytes()).hexdigest();assert before=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
worker=(rep/'simulate.py').read_bytes();assert sha256(worker).hexdigest()=='3392d5d6095aad1ad9f71d28ee6856ae9eb19915bd0cfd467455523eb02bb6f3'
ns={'__name__':'sampler_check'};exec(compile('\n'.join(worker.decode().splitlines()[:90]),'<pinned worker sample()>','exec'),ns)
raw=ns['sample'](m)
assert (here/'fresh.txt.gz').read_bytes()==(rep/'fresh.txt.gz').read_bytes()
print('Cache rerun exact fresh bytes; separate full CDF test in audit.txt.')
with gzip.open(archive/'corpus-T1-star.txt.gz','rt',encoding='utf8') as f: poems=[m.encode(line.rstrip('\n').replace('⏎','\n')) for line in f]
assert len(poems)==5000 and all(len(p)==81 and p[0]==0 for p in poems)
start=30001;batch=20;wrong=0;tested=0
with torch.inference_mode():
    for j in range(0,len(poems),batch):
        probs=m.forward(torch.tensor(poems[j:j+batch])[:,:-1]).softmax(-1)
        for k,row in enumerate(probs):
            g=torch.Generator().manual_seed(start+j+k)
            # At temperature 1 with no token mask, unlike generate().
            got=[int(torch.multinomial(p,1,generator=g)) for p in row]
            wrong+=sum(x!=y for x,y in zip(got,poems[j+k][1:]));tested+=len(got)
print('D19 T1* independent replay: seeds',start,'through',start+len(poems)-1,'poems',len(poems),'draws',tested,'mismatches',wrong)
assert wrong==0 and tested==400000
assert before==sha256(mp.read_bytes()).hexdigest()
print('PASS stock checks; weights unchanged',before)
