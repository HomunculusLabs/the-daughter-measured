"""Common helpers for independent verification; imports only lane loader, never the worker."""
import sys, os, math, hashlib, csv, time, copy
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR
import torch as t
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
R=Path('../20261225-burn-D73')
WPATH=Path(WDIR)/'model.safetensors'
H='layers.0.heads.1'
EXPECTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
starts={'discovery-stock':730251000,'confirm-stock':730259000,'confirm-off':730259000}
sizes={'discovery-stock':384,'confirm-stock':1536,'confirm-off':1536}
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else Path(x).read_bytes()).hexdigest()
def gate(s):
    w=sha(WPATH)
    print(s,'weights sha256',w,'verifier PREREG',sha('PREREG.md'),'target PREREG',sha(R/'PREREG.md'),flush=True)
    assert w==EXPECTED

def launch():
    gate('start')
    m=load(threads=1)
    print('torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),m.embed.device,m.embed.dtype,flush=True)
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    cut=copy.deepcopy(m);cut.W[H+'.v'].zero_()
    return m,cut

def texts(name):
    lines=(R/(name+'.txt')).read_text().splitlines()
    lines=[s.replace('␠',' ').replace('⏎','\n') for s in lines]
    assert len(lines)==sizes[name] and all(len(s)==81 and s.startswith('~') and '＊' not in s for s in lines)
    return lines

def tokenrows(m,name):return t.tensor([[m.id[c] for c in s] for s in texts(name)])

def ledger(f):
    with (R/(f+'.tsv')).open() as a:
        it=csv.reader(a,delimiter='\t'); cols=next(it); assert cols[0]=='cluster'
        data=t.tensor([list(map(float,r)) for r in it]); assert data.isfinite().all() and t.equal(data[:,0],t.arange(len(data)))
        return dict(zip(cols[1:],data.T[1:]))

def checkrows(f,computed,eps=1e-9):
    saved=ledger(f); errors={}
    for key,v in computed.items():
        assert key in saved and v.shape==saved[key].shape,(f,key,v.shape)
        errors[key]=(v-saved[key]).abs().max().item()
    worst=max(errors,key=errors.get)
    print('independent recomputation',f,'columns',len(errors),'of',len(saved),'rows',len(saved[worst]),'max_abs_deviation',errors[worst],'at',worst,flush=True)
    assert all(m<=eps for m in errors.values()),[(k,v) for k,v in errors.items() if not v<=eps]

def receipt(f):
    class Log:
        def __init__(self):self.file=open(f,'w',buffering=1)
        def write(self,s):self.file.write(s);return sys.__stdout__.write(s)
        def flush(self):self.file.flush();sys.__stdout__.flush()
    sys.stdout=Log()
