"""Independent D143-v path replay; dpy replay.py. No imports from worker."""
import sys
sys.dont_write_bytecode=True
import hashlib, copy, json, os, time
from pathlib import Path
import torch
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR

torch.set_grad_enabled(False)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
root=Path('../20261227-burn-D143')
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
w=Path(WDIR)/'model.safetensors'
log=open('replay.txt','w',encoding='utf-8')
def emit(*args):
    print(*args,flush=True);print(*args,file=log,flush=True)
start=time.monotonic()
meta=json.loads((root/'sampling.json').read_text())
assert meta['before']==meta['after']==sha(w)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
emit('D143-v replay start sha256',sha(w),'threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__)
stock=load(threads=1)
assert stock.embed.device.type=='cpu' and stock.embed.dtype==torch.float64 and torch.get_num_threads()==1
assert stock.generate('~',80,temperature=0.85,seed=20261227)+'\n'==(root/'poem.txt').read_text()
emit('Ritual 20261227 exactly reproduced from stock.')
# Disable copying by replacing only the additive pointer prior with -inf in a
# private in-memory mapping; use the stock forward method for BOTH modes.
vocab_only=copy.copy(stock)
vocab_only.W={**stock.W,'position.2':torch.full_like(stock.W['position.2'],-torch.inf)}
cues='春夏秋冬'; words='花聲'; block=[1]+stock.encode(cues); targets=stock.encode(words)
frames=['~S','~初S','~S天','~S的','~S。','~S天。','~S又來了。','~又是S天。']
assert len(set(block+targets))==7
sizes={'free':128,'shared':64}
# A fresh risk and immediate probability per seed, word, cue and mode; no
# saved scores used for those values. NaN sentinels for incomplete fills.
risks={k:torch.full((8,n,2,2,4,2),torch.nan) for k,n in sizes.items()}
counts={k:0 for k in sizes}; maskchecked=0; total_forward=0; err=0.; probes=0
bsize=4
for a in range(0,128,32):
    src=root/f'paths-{a:03}.pt'
    assert sha(src)==meta['parts'][src.name]
    groups=torch.load(src,weights_only=True,map_location='cpu')
    assert set(groups)=={k for k,n in sizes.items() if a<n}
    for f,frame in enumerate(frames):
        prompts=torch.tensor([stock.encode(frame.replace('S',c)) for c in cues])
        assert len(frame)+80<=stock.c['period'] and not torch.isin(prompts,torch.tensor([1]+targets)).any()
        assert [stock.decode(r) for r in prompts.tolist()]==[frame.replace('S',c) for c in cues]
        for name,(X,H,W) in groups.items():
            assert X.shape==(8,32,2,5,4,80) and H.shape==X.shape+(2,) and W.shape==(8,32,2,2,4,80)
            assert 0<=X[f].min() and X[f].max()<384 and not torch.isin(X[f],torch.tensor(block)).any()
            assert torch.isfinite(H[f]).all() and (H[f]>=0).all() and (H[f]<1).all()
            s=40 if name=='shared' else 0
            if s:
                for j in range(32):
                    donor=(a+j)%4
                    donor_path=groups['free'][0][f,j,0,:,donor]
                    assert torch.equal(X[f,j,0,:,donor],donor_path)
                    assert (X[f,j,...,:s]==donor_path[None,:,None,:s]).all()
                assert H[f,...,:s,:].count_nonzero()==W[f,...,:s].count_nonzero()==0
            for z,tok in enumerate(targets):
                act=X[f,:,:,1+z]; aux=X[f,:,:,3+z]
                assert not (act[...,:40]==tok).any() and not (aux==tok).any()
                first=(act!=aux).long().cumsum(-1)==1
                split=first & (act!=aux)
                assert (act[split]==tok).all() and torch.equal((act==tok).any(-1),split.any(-1))
            for p,m in enumerate([stock,vocab_only]):
                for j0 in range(0,32,bsize):
                    j1=j0+bsize
                    paths=X[f,j0:j1,p].long()
                    feed=torch.cat((prompts.expand(bsize,5,-1,-1),paths[...,:79]),-1).flatten(0,2)
                    # Repeated full prefixes in coupled arms require one call.
                    u,rev=torch.unique(feed,dim=0,return_inverse=True)
                    total_forward+=len(u)
                    lp=m.forward(u)[:,-80:,:]/0.85
                    lp[...,block]=-torch.inf
                    prob=lp.softmax(dim=-1)[rev].reshape(bsize,5,4,80,384)
                    actual=prob[...,s:,targets]
                    ref=H[f,j0:j1,p,:,:,s:,:]
                    mx=(actual-ref).abs().max().item()
                    assert mx<1e-9,(name,a,f,j0,p,mx)
                    err=max(err,mx);probes+=actual.numel()
                    for z,tok in enumerate(targets):
                        q=prob[:,3+z,:,40:,tok]
                        # In reverse, given the current history, first-hit risk
                        # is hazard now plus the surviving mass times next risk.
                        later=torch.zeros_like(q[...,0])
                        for h in q.flip(-1).unbind(-1): later=h+(1-h)*later
                        risks[name][f,a+j0:a+j1,p,z]=torch.stack((later,q[...,0]),-1)
                    for i in range(bsize):
                        seed=143270001+f*1000+a+j0+i
                        def draw(weights):
                            g=torch.Generator().manual_seed(seed)
                            return torch.multinomial(weights,1,generator=g).flatten()[s:]
                        for arm in range(5):
                            for c in range(4):
                                pr=prob[i,arm,c]
                                if arm:
                                    target=targets[(arm-1)%2]
                                    if arm>2:
                                        assert torch.equal(draw(pr)==target,W[f,j0+i,p,arm-3,c,s:])
                                    pr[:(40 if arm<3 else 80),target]=0
                                assert torch.equal(draw(pr),paths[i,arm,c,s:]),(seed,name,p,arm,c)
                                counts[name]+=1;maskchecked+=80-s
        emit('replay',a,frame,'ok; max probability error',f'{err:.8g}','elapsed',round(time.monotonic()-start,1))
for name,r in risks.items():
    assert torch.isfinite(r).all() and counts[name]==8*sizes[name]*2*4*5
    for p,flag in enumerate(('ON','OFF')):
        for z,word in enumerate(words):
            y=r[:,:,p,z].mean((0,1))*100; x=y[0];ctrl=y[1:].mean(0)
            emit(name,flag,word,'stock recalculated % 41–80 / step 41',' '.join(f'{a:.7f} vs {b:.7f} ({a-b:+.7f})' for a,b in zip(x,ctrl)))
assert sha(w)==meta['before']
torch.save(risks,'replay-risk.pt')
emit('Recomputed hazards and risks from full forward; independently seeded multinomial paths verified:',counts,'total',sum(counts.values()),'generated draws',maskchecked,'(shared: 41–80 only; first 40 donor checked separately).')
emit('Teacher-forced sequences after local dedup',total_forward,'target probabilities verified',probes,'max abs discrepancy',f'{err:.10g}')
emit('Replay OK, weights unchanged',sha(w),'replay-risk.pt sha256',sha(Path('replay-risk.pt')))
log.close()
