"""Re-generate D64 with my own fused incremental decoder. All external inputs read-only."""
import sys
sys.dont_write_bytecode=True
import os, time, json
from collections import defaultdict, Counter
from pathlib import Path
from generate_stock import digest, prompts, cases, here, WDIR, load, torch
from torch.nn.functional import linear

WFILE=Path(WDIR)/'model.safetensors'
EXPECTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log=(here/'replay.log').open('w',encoding='utf-8')
def emit(*parts):
    print(*parts,flush=True); print(*parts,file=log,flush=True)

def norm(x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)

@torch.inference_mode()
def generate(m,jobs):
    # Combine q,k,v across both heads. Store the first half of a key in the NEXT slot.
    w=m.W; n=len(jobs); L=len(jobs[0][5]); D=m.c['width']; H=D//2; T=L+80
    assert D==128 and m.c['layers']==m.c['heads']==2 and T<=m.c['period']
    y=torch.zeros((T,n),dtype=torch.int64)
    y[:L]=torch.tensor([m.encode(j[5]) for j in jobs]).T
    g=[torch.Generator().manual_seed(j[4]) for j in jobs]
    def packed(l,t): return torch.cat([w[f'layers.{l}.heads.{i}.{t}'] for i in (0,1)])
    proj=[torch.cat([packed(l,t) for t in 'qkv']) for l in (0,1)]
    merged=[torch.cat([w[f'layers.{l}.heads.{h}.o'] for h in (0,1)],dim=1) for l in (0,1)]
    embeds=m.embed.contiguous(); table=linear(norm(embeds),proj[0]); unemb=m.unembed.contiguous()
    pproj=torch.cat([w['pointer.q'],w['pointer.k']])
    pos=torch.stack([w[f'position.{i}'] for i in (0,1)])[:,None,:,:]
    key=m.embed.new_zeros((2,2,n,T,D)); val=torch.empty_like(key); pk=m.embed.new_zeros((n,T,D))
    scale=D**0.5
    for t in range(T-1):
        x=embeds[y[t]]
        for l in range(2):
            qkv=table[y[t]] if l==0 else linear(norm(x),proj[l])
            q,k,v=qkv.view(n,3,2,D).permute(1,2,0,3).unbind(0)
            key[l,:,:,t+1,:H]=k[:,:,:H]; key[l,:,:,t,H:]=k[:,:,H:]
            val[l,:,:,t]=v
            a=(key[l,:,:,:t+1] @ q.unsqueeze(-1)).squeeze(-1) / scale
            att=(a+pos[:,:,t,:t+1]).softmax(-1).unsqueeze(-2)
            ctx=(att @ val[l,:,:,:t+1]).squeeze(-2).transpose(0,1).reshape(n,2*D)
            x=x+linear(ctx,merged[l]); mid=linear(norm(x),w[f'layers.{l}.first']).clamp_min_(0)
            x=x+linear(mid,w[f'layers.{l}.second'])
        x=norm(x)
        q,k=linear(x,pproj).chunk(2,-1)
        pk[:,t+1,:H]=k[:,:H]; pk[:,t,H:]=k[:,H:]
        if t<L-1: continue
        ptr=torch.bmm(pk[:,:t+1],q.unsqueeze(-1)).squeeze(-1)/scale+w['position.2'][t,:t+1]
        lp=linear(x,unemb,w['bias'][t]); p=torch.cat((lp,ptr),1).softmax(1)
        v,c=p.split([len(m.vocab),t+1],1)
        mass=v+torch.zeros_like(v).scatter_add_(1,y[:t+1].T,c)
        mass[:,1]=0
        probs=(mass.log()/0.85).softmax(1)
        y[t+1]=torch.cat([torch.multinomial(dist,1,generator=rng) for dist,rng in zip(probs,g)])
    assert not (y==1).any()
    return [m.decode(ids) for ids in y.T.tolist()]

def main():
    t0=time.monotonic(); w0=digest(WFILE); assert w0==EXPECTED
    emit('Verifier prereg SHA256',digest(here/'PREREG.md'),'weights pre',w0)
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    emit('CPU torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'float64 n=80 temperature=0.85')
    primes=prompts('20261225-neon1-D48'); assert primes==prompts('20261225-xmas-D64')
    jobs=list(cases(primes)); assert len(jobs)==1910
    rows=[json.loads(l) for l in (here/'stock.jsonl').read_text().splitlines()]
    assert [r[:-1] for r in rows]==[list(j) for j in jobs[:len(rows)]]
    reference={(j[5],j[4]):j[5]+j[-1] for j in rows}
    # Cover non-anchor arms and the bare starter too, via stock reference.
    for group,arm in [('E1','R'),('E1','C'),('fresh','R'),('fresh','C'),('E2','Cx'),('U','U')]:
        _,_,_,_,seed,prompt,_=next(j for j in reversed(jobs) if j[0]==group and j[3]==arm)
        reference[prompt,seed]=m.generate(prompt,80,temperature=0.85,seed=seed)
    emit('Stock reference checks prepared',len(reference),'including complete stock.jsonl rows',len(rows))
    seen=set(); groups=defaultdict(list)
    for j in jobs: groups[len(j[5])].append(j)
    with (here/'replay.jsonl').open('w',encoding='utf-8') as f:
        for L,queue in groups.items():
            for j0 in range(0,len(queue),128):
                batch=queue[j0:j0+128]; results=generate(m,batch)
                for job,txt in zip(batch,results,strict=True):
                    phase,i,j,arm,seed,prompt,target=job
                    key=(prompt,seed)
                    assert key not in seen and txt.startswith(prompt) and len(txt)==L+80
                    if key in reference: assert txt==reference[key], (job,txt,reference[key])
                    seen.add(key)
                    print(json.dumps([*job,txt[L:]],ensure_ascii=False),file=f)
                f.flush();emit('Fused replay',len(seen),'elapsed %.1fs'%(time.monotonic()-t0))
    assert len(seen)==1910 and seen.issuperset(reference)
    emit('All stock reference checks passed verbatim:',len(reference),'of',len(reference))
    emit('Total sequences',len(seen),'0 unknown tokens. sha256',digest(here/'replay.jsonl'))
    emit('weights post',digest(WFILE)); assert digest(WFILE)==w0

if __name__=='__main__':
    main()
    log.close()
    # The independent statistics run sequentially inside this same CPU slot.
    import runpy
    runpy.run_path(str(here/'audit.py'),run_name='__main__')
