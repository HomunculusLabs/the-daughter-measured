"""Supplemental repeat of the worker's deterministic search and reader control only.
Does not generate any new candidates/seeds beyond D159, and is not the independent
witness or incidence audit. Forward checks in audit.py and replay.py are separate.
"""
import sys
sys.dont_write_bytecode=True
from replay import t,src,pre,setup,raw,sha,guards,log
from audit import score
from types import ModuleType
from pathlib import Path
import json,math

# Load only the two unaltered, hash-gated, read-vetted sources. The interface
# restricts the search's output to a distinct file in the verifier directory.
class Artifact:
    def __init__(self,filename): assert filename=='search.json'
    def write_text(self,text): return Path('frozen-search.json').write_text(text)

def gold(z,k):
    v=z.clone(); v[...,1]=-t.inf
    if k: v[v<=v.sort(descending=True).values[...,k:k+1]]=-t.inf
    return (v/.85).softmax(-1)

def witness(m,text,label):
    r,k,p,_,miss=score(m,text); log('frozen',label,text,k,'rejected at k-1',miss)
    assert f'{label} {text!r} draws {len(r)} ranks {r} k {k}' in raw
    return k,{n:math.prod(p[n]) for n in {k,200}},r

messages=[]
def track(*args):
    s=' '.join(str(a) for a in args); messages.append(s); log('frozen',s)
    assert s in raw,s

def source(name,digest):
    path=src/(name+'.py'); assert sha(path)==digest and digest in raw
    mod=ModuleType(name); sys.modules[name]=mod
    exec(compile(path.read_text(),str(path),'exec'),vars(mod))
    return mod

@t.inference_mode()
def main():
    m=setup(); shim=ModuleType('analyze'); sys.modules['analyze']=shim
    vars(shim).update(t=t,T=80,K=200,TEMP=.85,PRE=pre,Path=Artifact,json=json,witness=witness,gold=gold,log=track)
    log('Supplement: original fixed search seed 1592701 with original reader and optimization code, verifier path scoring and output location. No new search stream.')
    reader=source('reader','8e0037f79e318dcd0855b4275886f317cb139bde3dfa4c8a1b711f2fbb7a06ec')
    opt=source('optimize','86afdeb3922f038b6b0ceaf7a1c01470c1b6425833d9bbe274768834f0c9d5dd')
    opt.search(m)
    ref=json.loads((src/'search.json').read_text()); rerun=json.loads(Path('frozen-search.json').read_text())
    for k in ref['prob']: assert math.isclose(ref['prob'][k],rerun['prob'][k],rel_tol=1.e-12)
    del ref['prob'],rerun['prob']; assert ref==rerun
    assert any(s.startswith('reader PASS') for s in messages) and any(s.startswith('refinement rounds') for s in messages)
    log('Frozen search replay PASS: same early mass, budget, ranks and winner, products match to tolerance.')
    guards('D159-v frozen end')

if __name__=='__main__': main()
