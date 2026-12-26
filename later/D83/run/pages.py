"""Campaign dpy pages.py; KV writer following D30, stock generate is the oracle."""
import sys
sys.dont_write_bytecode = True
import json, math, time, hashlib, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, load
import torch as t
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
LOCK='910864110a504b3d976a67591ea829bf49f6c30d6bea12250fbcaa96dd879db9'
N, FIRST, LEN, TEMP=2048, 83000001, 80, 0.85
PAGE=Path('stock.jsonl')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stamp(stage):
    wh = digest(Path(WDIR)/'model.safetensors')
    ph = hashlib.sha256(Path('PREREG.md').read_bytes().split(b'\n## Run notes')[0]).hexdigest()
    print(stage,'sha256 weights',wh,'prereg locked part',ph,'with notes',digest('PREREG.md'))
    assert wh == SHA and ph == LOCK

def rms(x):
    return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()

def sample(p):
    x=p.log()
    x[...,1]=-t.inf
    return (x/TEMP).softmax(-1)

def fast(m,seeds):
    B, H, V = len(seeds), m.c['width'],m.c['vocab']
    w=m.W
    rng=[t.Generator().manual_seed(s) for s in seeds]
    K,VV,prev={},{},{}
    def step(x,name,idx,j):
        if j==0:
            K[name]=t.empty(B,LEN,H)
            VV[name]=t.empty(B,LEN,H)
            prev[name]=t.zeros(B,H//2)
        k=x@w[name+'.k'].T
        K[name][:,j] = t.cat((prev[name],k[:,H//2:]),-1)
        prev[name] = k[:,:H//2]
        q=x@w[name+'.q'].T
        return t.bmm(K[name][:,:j+1],q.unsqueeze(2)).squeeze(-1)/math.sqrt(H) + w['position.'+str(idx)][j,:j+1]
    page=t.full((B,LEN+1),m.id['~'])
    for j in range(LEN):
        x=m.embed[page[:,j]]
        for l in range(2):
            r=rms(x); add=0
            for h in range(2):
                n=f'layers.{l}.heads.{h}'
                a=step(r,n,h,j).softmax(-1)
                VV[n][:,j]=r@w[n+'.v'].T
                add=add + (a[:,None,:]@VV[n][:,:j+1])[:,0]@w[n+'.o'].T
            x=x+add
            x=x+(rms(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
        r=rms(x)
        z=r@m.unembed.T+w['bias'][j]
        raw=t.cat((z,step(r,'pointer',2,j)),-1).softmax(-1)
        probs=sample(raw[:,:V].scatter_add(1,page[:,:j+1],raw[:,V:]))
        for b,g in enumerate(rng):
            page[b,j+1]=t.multinomial(probs[b],1,generator=g)[0]
    return page

def write(m):
    start=time.monotonic()
    print('stock bare ~',N,'seeds',FIRST,FIRST+N-1,'length',LEN,'temp',TEMP,'threads',t.get_num_threads())
    with open('stock.part','w',encoding='utf8') as out:
        for k in range(0,N,128):
            rows=fast(m,range(FIRST+k,FIRST+min(N,k+128)))
            for ix,row in enumerate(rows.tolist()):
                text=m.decode(row)
                if k+ix in {0,N//2,N-1}:
                    assert m.generate('~',LEN,temperature=TEMP,seed=FIRST+k+ix)==text
                    print('PASS stock.generate seed',FIRST+k+ix)
                print(json.dumps(text,ensure_ascii=False),file=out)
            print('rows',min(N,k+128),'elapsed',round(time.monotonic()-start,1))
    os.replace('stock.part',PAGE)
    print(PAGE,digest(PAGE))

if __name__=='__main__':
    sys.stdout.reconfigure(line_buffering=True)
    stamp('writer start')
    model=load(threads=1)
    assert t.get_num_threads()==1
    write(model)
    stamp('writer end')
