"""CPU-only generation replay. Never import the worker's model patch or write outside this run."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, hashlib, contextlib, math
here=Path(__file__).resolve().parent
assert Path.cwd()==here
src=here.with_name('20261227-burn-D178')
old=here.with_name('20261227-burn-D108')
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import WDIR, load
import torch

def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def get(d): return json.loads((d/'texts.json').read_text())
weights=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
manifest=json.loads((src/'manifest.json').read_text())

def norm(z): return z*torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+1.e-6)

def vocab_only(m,token,save=None):
    # Do not compute the pointer. Recover the next-token law directly from the residual stream.
    w=m.W
    n=len(token)
    hidden=m.embed[token]
    for i in range(m.c['layers']):
        r=norm(hidden); prefix='layers.%d.'%i
        y=hidden
        for k in range(m.c['heads']):
            name=prefix+'heads.'+str(k)
            q,keys,v=(r @ w[name+'.'+letter].T for letter in 'qkv')
            d=q.shape[-1]//2
            shifted=torch.zeros_like(keys)
            shifted[:,d:]=keys[:,d:]; shifted[1:,:d]=keys[:-1,:d]
            s=(q/math.sqrt(q.shape[1])) @ shifted.T + w['position.'+str(k)][:n,:n]
            att=torch.softmax(torch.tril(s)+torch.full_like(s,float('-inf')).triu(diagonal=1),1)
            if save is not None: save[name]=att
            y=y + (att @ v @ w[name+'.o'].T)
        ff=(norm(y) @ w[prefix+'first'].T).clamp_min(0)
        if save is not None: save[prefix+'mlp']=ff
        hidden=y+ff @ w[prefix+'second'].T
    return norm(hidden) @ m.unembed.T+w['bias'][:n]

def free_off(m,seed):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    path=[m.id['~']]
    for step in range(80):
        logits=vocab_only(m,path)[-1]
        logits[1]=-math.inf
        p=torch.softmax(logits/.85,dim=0)
        path.append(torch.multinomial(p,1,generator=rng).item())
    return ''.join(m.vocab[i] for i in path)

@torch.no_grad()
def main():
    print('D178-v model replay sha start',digest(weights))
    assert digest(weights)==expected==manifest['weights_start']==manifest['weights_end']
    assert digest(weights.parents[2]/'daughter.py')==manifest['sampler_sha']
    m=load(threads=1); assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    print('torch',torch.__version__,m.embed.device,'threads',torch.get_num_threads())
    token=m.encode('~我愛你。我愛你。'); ck={}; scratch={}
    stock=m.forward(torch.tensor([token]),cache=ck)[0].exp()
    raw=vocab_only(m,token,scratch).softmax(-1)
    ptr=ck.pop('copy')[0]
    assert len(ck)==manifest['cached_equal'] and scratch.keys()==ck.keys()
    hidden_err=max((v[0]-scratch[n]).abs().max().item() for n,v in ck.items())
    # Recombine the two independent branches accounting for repeated targets.
    mixed=raw*(1-ptr.sum(-1,keepdim=True))
    for t,x in enumerate(token): mixed[:,x]+=ptr[:,t]
    err=(stock-mixed).abs().max().item()
    assert manifest['on_mass']==ptr.sum().item()>0 and manifest['off_mass']==0 and err<1e-12 and hidden_err<1e-12
    print('probe copy mass ON',ptr.sum().item(),'OFF pointer absent; matched',len(ck),'upstream caches, max abs',hidden_err,'recombined stock prob error',err)
    for root,seeds,name in [(old,[810812001],'D108 anchor'),(src,range(917802001,917802121),'D178 fresh')]:
        texts=get(root); matched=0
        if root==src: assert sorted(map(int,texts))==list(seeds)
        for s in seeds:
            on=m.generate('~',n=80,temperature=.85,seed=s)
            off=free_off(m,s)
            for arm,val in [('ON',on),('OFF',off)]:
                assert val.replace('\n','⏎')==texts[str(s)][arm],(s,arm)
                matched+=1
        print(name,'seeds',min(seeds),'to',max(seeds),'bare ~, 80 draws, temperature 0.85, exact ON stock + OFF direct logits',f'{matched}/{2*len(seeds)}')
    date_poem=m.generate('~',n=80,temperature=.85,seed=20261227)
    assert date_poem+'\n'==(src/'poem.txt').read_text()
    assert all(date_poem.replace('\n','⏎')!=t for d in get(src).values() for t in d.values())
    print('poem.txt excluded, exact 20261227 stock',digest(src/'poem.txt'))
    assert digest(weights)==expected
    print('D178-v model replay PASS sha end',digest(weights))

with Path('model.txt').open('w',encoding='utf-8') as fp, contextlib.redirect_stdout(fp): main()
print(Path('model.txt').read_text(),end='')
