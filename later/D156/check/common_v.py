import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
import json, csv, os, contextlib, time, re, math, importlib.util, statistics as st
home=Path.cwd(); assert home.name=='20261227-burn-D156-v'
A=home.parent/'20261227-burn-D156'
D=home.parent/'20261224-wave4-D36'
P=home.parent/'20261225-burn-D36-repl.cut1'
corpus=home.parent/'20261224-wave3-D19/corpus-T1-star.txt.gz'
wdir=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
N=57330
sha=lambda p:sha256(p.read_bytes()).hexdigest()
pr='0994ce799df22b9ce4f1186dfa6ea20b651d15979b63c1f5030eb52f59e9735f'
ws='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def guard():
    for p,h in ((wdir/'model.safetensors',ws),(wdir/'config.json','36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'),(A/'PREREG.md',pr),(A/'output.txt','935529359eb93871909798aaee2f0bf019ee365b07cf84f77c60d29a1953586b')):
        y=sha(p); print(p.parent.name,p.name,y);assert y==h
    print('Verifier PREREG.md',sha(home/'PREREG.md'))
def load1():
    sys.path.insert(0,str(home.parents[1]));from tools.common import load
    import torch
    model=load(threads=1); B=model.W['bias']
    print('torch',torch.__version__,'cpu',B.device,'nice',os.nice(0),'threads',torch.get_num_threads());assert torch.get_num_threads()==1 and B.device.type=='cpu'
    t=[round(z)-1 for z in (B[-1].softmax(0)*(N+len(model.vocab))).tolist()]
    L=torch.tensor(t,dtype=torch.float64)+1
    assert min(t)==0 and sum(t)==N and torch.equal((L/L.mean()).float().double().log().float().double().expand_as(B), B)
    return model,t
def tsv(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def save(file,f):
    t=time.monotonic()
    with open(file,'w',encoding='utf8',buffering=1) as log, contextlib.redirect_stdout(log):
        guard();f();guard(); print('COMPLETE',file,'wall seconds',round(time.monotonic()-t,2))
    print(file,sha(Path(file)))
def gate():
    print('venv',sys.version,'numpy?',importlib.util.find_spec('numpy') is not None)
    m,t=load1(); print('census',len(t),sum(t), t[:2]); assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(A/'poem.txt').read_text(); print('poem.txt matches stock at 20261227')
    o=(A/'output.txt').read_text();reg=(A/'registered.txt').read_text(); first=(A/'attempt1.txt').read_text()
    assert o.startswith((A/'simulation.txt').read_text());assert reg.replace(sha(A/'registered.py.txt'),sha(A/'analyze.py'))==o[:o.index('\nPOST HOC,')] + o[o.index('FINAL /PREREG'):]
    for p in ([A/n for n in ('analyze.py','simulate.py','scatter.cpp','worlds.tsv','predictions.tsv','witness.tsv','observed.json','poem.txt','DEVIATIONS.md','POSTHOC.md','registered.txt')] + [D/'analyze.py',D/'fake-pairs.json',D/'displacement.tsv',P/'scale.tsv',P/'worlds.py',P/'fresh.py',corpus]):
        print(p.parent.name,p.name,sha(p));assert sha(p) in o
    for n in ('attempt1.py.txt','attempt1.cpp.txt'):assert sha(A/n) in first
    for text in (o,reg,first,(A/'diagnostic.txt').read_text()):assert pr in text and ws in text
    for p in ('PREREG.md','attempt1.txt','attempt1.tsv','DEVIATIONS.md','simulation.txt','registered.txt','POSTHOC.md','output.txt','brief.md'):
        print('mtime',p,(A/p).stat().st_mtime_ns)
    print('registered numerics unchanged. fake-pair fields:',json.loads((D/'fake-pairs.json').read_text())[0].keys())
if __name__=='__main__':save('gate.txt',gate)
