"""Functional spot checks of production draws against full causal Daughter.forward.
Run with campaign dpy once the model job and report are done. Only checks saved data.
"""
import sys, hashlib, json, copy
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd().parent.parent))
from tools.common import load, WDIR
import torch as t
t.set_default_dtype(t.float64); t.set_grad_enabled(False)
def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def data(f): return t.load(f,weights_only=True,map_location='cpu')
D=data('main.pt'); weights=Path(WDIR)/'model.safetensors'; expected=D['meta']['SHA']
assert expected==digest(weights)
for line in Path('reader-lock.txt').read_text().splitlines():
    h,p=line.split(); assert h==digest(p)
m=load(threads=1); e=m.embed
# Fit with the Gram matrix this time.
X=e[m.encode('妳你她我他汝吾們')]; X-=X.mean(0); coeff=t.linalg.eigh(X@X.T)[1][:,-1]; v=coeff@X
pc=v/v.norm()*t.sign(X[3]@v)
han=t.tensor([ch.isalpha() for ch in m.vocab]); signs=m.encode('~。，？！\n '); assert (~han).sum()==len(signs)+1
lex=[m.encode(s) for s in ['何亦未之與此若猶而兮於者','那呢啊就沒吧個很啦哪怎嘛','與此若而於者']]
rand=t.Generator().manual_seed(1422701); free,rpl=[t.rand(1024,64,2,generator=rand) for _ in range(2)]
def predict(n,z):
    lp=n.forward(z[:,:64]); lp[:,:,1]=-t.inf
    return (lp/.85).softmax(-1)
def rate(p): return t.stack([p[...,idx].sum((1,2)) for idx in lex],1)
def reweight(p,tokens):
    q=p.clone(); q[:,:,~han]=0.; q/=q.sum(2,keepdim=True); q[~han[tokens]]=0.; return q
err=[]; draws=0; frows=0; cells=0
randv=t.Generator().manual_seed(1422703)
for i in range(-1,19):
    control=i!=-1
    if control:
        d=data(f'control{i:02}.pt'); v=t.randn(128,generator=randv); u=v/v.norm(); rows=list(range(i,96,48))
    else:
        d=D; u=pc; rows=[0,95,127,128,357,656,863,1023]
    pages=d['seq']; stats=d['stats']; base=D['seq']['B'][rows]
    for w in [a for a in pages if ':' not in a]:
        n=copy.copy(m); n.embed=e.clone()
        if w!='B':
            delta=(d['fits'][w][0] if control else .20)*(-1 if w[1]=='O' else 1)
            n.embed[{'A':slice(None),'H':han,'S':~han}[w[0]]]+=delta*u
        f=predict(n,base); err.append((rate(f)-stats[w+':K'][rows]).abs().max().item()); frows+=len(rows)
        if not control: err.append((rate(reweight(f,base[:,1:]))-stats[w+':KH'][rows]).abs().max().item())
        for a,y in pages.items():
            if a.split(':')[0]!=w: continue
            z=y[rows]; p=predict(n,z); cs=p[:,:,signs].cumsum(2); hanp=p.clone(); hanp[:,:,~han]=0; hanp/=hanp.sum(-1,keepdim=True)
            if ':' in a:
                donor=a.split(':')[-1]; donor=base if donor=='B' else pages[w if donor=='self' else 'A'+donor][rows]
                slot=donor[:,1:]; l=slot.masked_fill(han[slot],-1); noise=rpl[rows,:,1]; path=reweight(p,slot)
            else:
                k=(cs<free[rows,:,0:1]).sum(-1); l=t.tensor(signs+[-1])[k]; noise=free[rows,:,1]; path=p
            proposal=t.where(l<0,(hanp.cumsum(2)<noise[:,:,None]).sum(2),l)
            assert t.equal(z[:,1:],proposal),(a,i)
            err.append((rate(path)-stats[a][rows]).abs().max().item()); draws+=proposal.numel(); cells+=1
assert max(err)<1e-8 and digest(weights)==expected
s=(f'Production validation using full noncached forward: {cells} free/replay cells (8 rows/main cell; 2 per control cell), {draws} sampled slots, 0 mismatches. Fixed rows {frows}. Max per-row absolute expected-count discrepancy {max(err):.3g}. Reader locks OK. Weights SHA256 {expected}.')
Path('checked.txt').write_text(s+'\n'); print(s)
