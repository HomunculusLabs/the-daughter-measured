"""Additional fidelity check on every poem driving a 疼 count or panel history.
For each saved poem teacher-force once through stock causal forward and, with a
fresh generator for that seed, replay the same 80 draws. If all match, induction
on the prefix verifies the entire chain. No replacement corpus is written.
"""
import sys
sys.dont_write_bytecode=True
import gzip,json,hashlib,csv
from pathlib import Path
base=Path.cwd()
assert base==Path(__file__).resolve().parent
source=base.parent/'20261225-burn-D26-repl'
sys.path.insert(0,str(base.parents[1]))
from tools.common import load,WDIR
import torch

def digest():return hashlib.sha256((Path(WDIR)/'model.safetensors').read_bytes()).hexdigest()
fp=open('replay.txt','w',buffering=1,encoding='utf8')
def report(*v): print(*v,file=fp);print(*v,flush=True)
@torch.inference_mode()
def verify():
    start=digest();report('replay start weights SHA256',start)
    assert start=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    torch.set_num_interop_threads(1)
    try:m=load(threads=1)
    except Exception as e:report('BLOCKED: stock load',str(e));raise
    for arm,low in [('anchor',26000001),('fresh',1726030001)]:
        with gzip.open(source/(arm+'.jsonl.gz'),'rt',encoding='utf8') as f:poems=[json.loads(l) for l in f]
        contain={i for i,w in enumerate(poems) if '疼' in w}
        panel=set(range(512)) if arm=='fresh' else set()
        picked=sorted(contain|panel)
        ok=0
        for start_id in range(0,len(picked),32):
            indices=picked[start_id:start_id+32]
            ids=torch.tensor([m.encode(poems[i]) for i in indices])
            lp=m.forward(ids[:,:-1]);lp[:,:,1]=-torch.inf
            pr=(lp/.85).softmax(-1)
            for i,v,expected in zip(indices,pr,ids[:,1:]):
                g=torch.Generator().manual_seed(low+i)
                actual=torch.cat([torch.multinomial(q,1,generator=g) for q in v])
                assert torch.equal(expected,actual),('mismatched draw',low+i,torch.where(expected!=actual)[0].tolist())
                ok+=len(expected)
        report(arm,'all 疼 poems',len(contain),'panel poems',len(panel),'union',len(picked),'stock seeded draws matched',f'{ok}/{80*len(picked)}')
    stop=digest();report('replay end weights SHA256',stop);assert start==stop
    # Secondary check: is the more complete comparison a better discriminator
    # than relying on a similar aggregate PERSON rate to 愛?
    with (source/'challenge.tsv').open(encoding='utf8') as f:
        rates={x['token']:float(x['person']) for x in csv.DictReader(f,delimiter='\t') if x['person']}
    ref=rates.pop('愛'); order=sorted(rates,key=lambda c:abs(rates[c]-ref))
    report('Exploratory only, independent verifier: absolute difference from 愛 mean PERSON, 疼 rank',f"{order.index('疼')+1}/{len(order)}",'closer tokens',''.join(order[:order.index('疼')]))
    report('ALL POSITIVE AND PANEL SEED CHECKS PASS')
if __name__=='__main__':verify()
