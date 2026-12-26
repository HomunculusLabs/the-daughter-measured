"""Independent stock replay. Run via dpy from D85-v. Reads, never runs, D85 artifacts."""
import sys, os, hashlib, json, time, csv, math, statistics
sys.dont_write_bytecode=True
from pathlib import Path
start=time.monotonic()
D=Path('../20261225-burn-D85')
out=Path('replay.txt').open('w',buffering=1)
def say(*parts):
    print(*parts,file=out); print(*parts,flush=True)
def digest(fn): return hashlib.sha256(fn.read_bytes()).hexdigest()
wd=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
say('D85-v stock replay',time.strftime('%Y-%m-%d %T %Z'),'sha256 start',digest(wd))
assert digest(wd)==expected
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load
import torch as t
t.set_grad_enabled(False)
m=load(threads=1)
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
say('threads',t.get_num_threads(),m.embed.device,m.embed.dtype,'torch',t.__version__)
f64=t.float64
manifest=json.loads((D/'cache.json').read_text())
for p in sorted(manifest):
    assert p=='sheet.txt' or p in [f'blocks/rows-{i:03d}.pt' for i in range(0,576,24)]
    assert digest(D/p)==manifest[p]
assert len(manifest)==25
rows=[t.load(D/p,weights_only=True,map_location='cpu') for p in sorted(manifest) if p!='sheet.txt']
assert all(r['code']==digest(D/'stream.py') and r['weight']==expected and r['id']==24*i for i,r in enumerate(rows))
ids=t.cat([r['ids'] for r in rows],1)
assert ids.shape==(2,576,641) and (ids[:,:,0]==m.id['~']).all() and not (ids==1).any()
roll={k:v for r in rows for k,v in r['roll'].items()}
assert len(roll)==100
say('D85 manifest and cache metadata OK. ids',list(ids.shape),'rolling twins',len(roll),'temp',0.85)
say('max bias deviation',float((m.W['bias']-m.W['bias'][0]).abs().max()),'max causal position shift (63)',[float((m.W[f'position.{k}'][63:,63:]-m.W[f'position.{k}'][:65,:65]).tril().abs().max()) for k in range(3)])
anchor=t.tensor([m.encode(m.generate('~',80,.85,s))[:-1] for s in range(1,25)])
ac={};m.forward(anchor,ac)
val=ac['copy'].sum(-1).mean().item();say('D01 anchor stock generate 1..24 length 80 C',val,f'{val:.3f}');assert f'{val:.3f}'=='0.261'
assert m.generate('~',640,.85,850001)==m.decode(ids[0,0].tolist())
say('stock generate seed 850001 640 exact')
# Each input page is scored at all positions causally by the unmodified model.
# A stock sampler only uses the latter 64 positions of pages after the first.
# Undo the scatter to find vocabulary mass, without any custom forward path.
def read(x,where):
    cache={}
    lp=m.forward(x,cache)[:,where]
    c=cache['copy'][:,where]
    p=lp.exp()
    mapto=x[:,None,:].expand_as(c)
    v=p.scatter_add(2,mapto,-c)
    assert v.min()>-1e-14 and (v.sum(2)+c.sum(2)-1).abs().max()<1e-11
    return p,c,v.clamp_min_(0)
def sample(p):
    q=p.pow(1/.85);q[...,1]=0.;q/=q.sum(-1,keepdim=True);return q
def ent(p):return -(t.xlogy(p,p)).sum(-1)
def mix(p):return p/p.sum(-1,keepdim=True)
# All rollout and slide measurements needed for the brief, compared per cell.
track=t.empty((2,576,640,3),dtype=f64) # C,H,Hv
slide=t.empty((576,8,8),dtype=f64) # Cf,Cp,Cc,Hf,Hp,Hc,Hkeep,top_same
phase=t.empty((96,8,4),dtype=f64)
errA=errB=0.; n_match=nr=0
for j,b in enumerate(rows):
    base=j*24;lim=base+24;sel=slice(base,lim)
    for arm in [0,1]:
        seq=ids[arm,sel]; draws=[]
        for page in range(9):
            prev=64*page; begin=64 if page else 0
            at=slice(prev+begin,prev+128)
            p,c,v=read(seq[:,prev:prev+128],slice(begin,None))
            qv=sample(v)
            q=sample(p) if arm==0 else qv
            tr=track[arm,sel,at]
            tr[...,0]=0 if arm else c.sum(-1);tr[...,1]=ent(q);tr[...,2]=ent(qv)
            draws.append(q)
            if arm or page==0: continue
            # Compare a teacher-forced rolling window to the corresponding page row.
            for di,d in enumerate([0,7,31,63] if base<96 else [0]):
                end=prev+65+d
                full=seq[:,end-128:end]
                pf,k,_=read(full,slice(-1,None));pf=pf.squeeze(1);k=k.squeeze(1)
                qf=sample(pf);hf=ent(qf)
                if base<96: phase[sel,page-1,di]=tr[:,d,1]-hf
                if d==0:
                    # Delete old slots from the aggregate directly. For fixed budget,
                    # add the lost mass back in proportion to retained slot weights.
                    gone=k[:,:63].sum(-1); left=k[:,63:].sum(-1)
                    partial=pf.scatter_add(1,full[:,:63],-k[:,:63]);assert partial.min()>-1e-14
                    partial.clamp_min_(0)
                    fixed=partial.scatter_add(1,full[:,63:],k[:,63:]*(gone/left).unsqueeze(1))
                    sl=slide[sel,page-1]
                    sl[:,0]=k.sum(-1);sl[:,1]=left/partial.sum(-1);sl[:,2]=tr[:,0,0]
                    sl[:,3]=hf;sl[:,4]=ent(sample(partial));sl[:,5]=tr[:,0,1]
                    sl[:,6]=ent(sample(fixed));sl[:,7]=(qf.argmax(1)==q[:,0].argmax(1)).double()
        errA=max(errA,float((track[arm,sel]-b['meas'][arm][:,:,[0,1,3]]).abs().max()))
        assert errA<1e-8
        # Replay torch.multinomial one draw at a time on stock conditional distributions.
        # Retain RNG state at 576 only for the 100 rolling controls.
        Q=t.cat(draws,1);gen={}
        for u in range(24):
            g=t.Generator().manual_seed(850001+base+u)
            def draw(part):return [int(t.multinomial(prob,1,generator=g)) for prob in part.unbind()]
            result=draw(Q[u,:576]);
            if not arm and base+u in roll: gen[u]=g.clone_state()
            result+=draw(Q[u,576:])
            assert result==seq[u,1:].tolist(),(base+u,arm)
            n_match+=len(result)
        if gen:
            ix=list(gen); twin=seq[ix,:593].clone()
            for step in range(577,593):
                pp=m.forward(twin[:,step-128:step])[:,-1].exp()
                for a,(u,prob) in enumerate(zip(ix,sample(pp))):
                    twin[a,step]=t.multinomial(prob,1,generator=gen[u]).item();nr+=1
            assert all(m.decode(twin[a,561:].tolist())==roll[base+u] for a,u in enumerate(ix))
    errB=max(errB,float((slide[sel]-b['probe'][:,:,0,[0,1,2,3,4,5,6,17]]).abs().max()))
    if base<96: errB=max(errB,float((phase[sel]-(b['probe'][...,5]-b['probe'][...,3])).abs().max()))
    assert errB<1e-8
    if j in (0,3,7,11,15,19,23):say('paired seed replay',lim,'seconds',round(time.monotonic()-start,2),'max errs',errA,errB)
assert n_match==576*640*2 and nr==100*16
say('Exact matching draws stock+OFF',n_match,'rolling',nr,'max C/H/Hv error',errA,'max slide metric error',errB)
# Cache small verifier-derived metrics only (no weights) for separate tabulation.
t.save({'tracks':track,'slides':slide,'phase':phase},'derived.pt')
say('derived.pt sha256',digest(Path('derived.pt')))
# Generate whole-seed draw indices to disk for the independent summary without
# taking another slot if the host is saturated. Use their seed schedule only.
import ctypes
for n,salt in [(576,0),(100,0),(100,1),(40,1)]:
    rng=t.Generator().manual_seed(852525+n+1009*salt)
    mat=t.randint(n,(6000,n),generator=rng).short().contiguous()
    with open(f'draws-{n}-{salt}.bin','wb') as f: f.write(ctypes.string_at(mat.data_ptr(),mat.numel()*mat.element_size()))
# Reproduce the worker's quoted software spot check using its check routine,
# after the independent all-seed computation above. Redirect reads to source;
# work directory unchanged, do not import/execute its generation or analysis.
import importlib.util, contextlib
spec=importlib.util.spec_from_file_location('reference_check',D/'checks.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
check.Path=lambda path:D/path
check.open=lambda path,**kw: (D/path).open('r',**kw)
say('D85 checks.py original, stock on quoted subset, read paths redirected only:')
with contextlib.redirect_stdout(out): check.confirm(m,576)
assert digest(wd)==expected
say('D85-v model checks PASS sha256 end',digest(wd),'elapsed',round(time.monotonic()-start,1))
