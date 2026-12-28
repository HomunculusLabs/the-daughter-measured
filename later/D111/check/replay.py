"""D111-v: regenerate a sample, check every raw draw using its causal prefix.
Run only using the burn dpy in this directory. No imports of D111 code.
"""
import sys, os, json, hashlib, time
from pathlib import Path as P
sys.dont_write_bytecode=True
sys.path.insert(0,str(P.cwd().parents[1]))
from tools.common import load, WDIR, Daughter
import torch
D=P('../20261227-burn-D111')
A=P('../20261225-burn-D34-reread-v/redo_candidates.jsonl')
w=P(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f): return list(map(json.loads,f.read_text().splitlines()))
start=time.monotonic()
assert digest(w)==expected
m=load(threads=1)
assert m.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15

# Construct the forbidden indices from the text directly, not with a cummax over IDs.
# The single step where a new latest opener is also a stop is impossible.
class Cut(Daughter):
    def __init__(self,model): self.__dict__.update(vars(model))
    def forward(self,ids,cache=None):
        assert ids.shape[0]==1
        self.text=self.decode(ids[0].tolist())
        return super().forward(ids,cache)
    def _scores(self,x,name,index):
        s=super()._scores(x,name,index)
        if name=='layers.0.heads.0':
            for t,ch in enumerate(self.text):
                if ch=='。':
                    key=self.text.rindex('~',0,t)
                    assert key<t and s[0,t,key].isfinite()
                    s[0,t,key]=-float('inf')
        return s
cut=Cut(m)

def free(seed,n,arms):
    for model,target in zip([m,cut],arms,strict=True):
        assert model.generate('~',n,temperature=0.85,seed=seed)==target[:n+1],(seed,n)

def causal(seed,model,t):
    # All timesteps in one causal forward; same independent CPU stream of multinomial draws.
    assert len(t)==97 and t.startswith('~') and all(c in model.id for c in t)
    cache={}
    lp=model.forward(torch.tensor([model.encode(t[:-1])]),cache)[0]
    lp[:,1]=-torch.inf
    ids=[]; g=torch.Generator(device='cpu').manual_seed(seed)
    for row in (lp/0.85).softmax(-1):
        ids.append(torch.multinomial(row,1,generator=g).item())
    assert model.decode(ids)==t[1:],(seed,model.__class__.__name__)
    assert cache['copy'].sum()>0
    a=cache['layers.0.heads.0'][0]
    for i,c in enumerate(t[:-1]):
        if c=='。':
            j=t.rindex('~',0,i)
            assert (a[i,j]==0).item()==(model is cut)
    return len(ids)

with torch.inference_mode():
    old=read(A); new=read(D/'candidates.jsonl')
    assert digest(A)=='3d5097ad13b8b852dd194b9c6bf2fb61cef4223d08843462fa893f788e447ec7'
    for _,s,ok,*arms in old[:8]: free(s,80,arms)
    assert m.generate('~',80,temperature=0.85,seed=20261227)+'\n'==(D/'poem.txt').read_text()
    for s,ok,*arms in new[:8]+new[-1:]:
        free(s,80,arms); free(s,96,arms)
    assert new[-1][1]
    n=0
    for s,ok,on,edited in new:
        n+=causal(s,m,on)+causal(s,cut,edited)
    assert n==len(new)*2*96 and digest(w)==expected
text=f'''D111-v independent generation replay. PREREG SHA256 {digest(P('PREREG.md'))}
CPU torch {torch.__version__} threads {torch.get_num_threads()} nice {os.nice(0)}, {m.embed.dtype}; weights before {expected}
D34 verifier archive sha256 {digest(A)}. First 8/8 ON + CUT pairs replayed exactly, 80 draws.
Ritual stock seed 20261227 matches D111 poem.txt SHA256 {digest(D/'poem.txt')}.
First 8 plus last fresh seed {new[-1][0]}: stock sampler, ~ prompt T=0.85; ON, CUT both exact, at 80 and 96 draws separately.
Full causal replay on every stored prefix, fresh ON/CUT with pointer, separate L0H0 stop-to-opener mask: {n}/{n} exact draws over {len(new)}/{len(new)} candidate pairs. Ledger SHA256 {digest(D/'candidates.jsonl')}.
Weights SHA256 after {digest(w)}; elapsed {time.monotonic()-start:.2f} s.
'''
P('replay.txt').write_text(text); print(text,end='')
