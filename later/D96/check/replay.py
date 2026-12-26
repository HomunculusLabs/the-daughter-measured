"""D96-v. Independent intervention and local-energy audit. Sole input model code: stock loader + Daughter.forward."""
import sys
sys.dont_write_bytecode=True
import time, os, hashlib, csv, statistics, math, traceback
from pathlib import Path
here=Path.cwd()
other=here.with_name('20261225-burn-D96')
sys.path.insert(0,str(here.parents[1]/'tools'))
t0=time.monotonic()
import torch as t
from common import load, WDIR, Daughter
from daughter import rms_norm
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
modelpath=Path(WDIR)/'model.safetensors'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def record(*args):
    print('[%.1fs]'%(time.monotonic()-t0),*args,flush=True)
def gate():
    a=sha(modelpath); b=sha('PREREG.md'); c=sha(other/'PREREG.md')
    record('D96-v',sha(__file__), 'stock',a,'PREREG verifier',b,'original',c)
    assert a=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and b=='dd943aa6ce409367660f9ec73b6bc3d9adfeecbae576e6a33f226868c76c5b6a' and c=='789ff06d2d0ed26bac6fbbd0b324f0077e8da73ffb11ab9d92ba3e22e8d66e8c'
def readtable(stem):
    with (other/(stem+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def rng(seed):return t.Generator().manual_seed(seed)
def init():
    gate()
    try:m=load(threads=1)
    except Exception as e:record('blocked:',repr(e)); raise
    w=m.W
    assert all(v.device.type=='cpu' and v.dtype==t.float64 for v in w.values()) and t.get_num_threads()==1
    keys=[row['matrix'] for row in readtable('atlas')]
    fixed=set(k for k in w if k.startswith('position.'))|{'bias','descriptors'}
    assert set(w)-fixed==set(keys) and len(keys)==len(set(keys))==26
    record('CPU',t.__version__, 'threads',t.get_num_threads(),'nice',os.nice(0), 'inventory',len(keys),len(w),sum(w[k].numel() for k in keys),sum(x.numel() for x in w.values()))
    return m,keys

def run(extra):
    m,keys=init(); w=m.W; backup={k:v.clone() for k,v in w.items()}
    config=dict(config=m.c,vocab=m.vocab)
    # Transpose before factorization; project the original map onto the retained singular directions.
    fac={k:t.linalg.svd(w[k].T, full_matrices=False) for k in keys}
    def drop(k,indices):
        keep=t.ones(128,dtype=t.bool); keep[indices]=False
        left=fac[k].Vh[keep]
        return left.T@(left@w[k])
    ritual=m.generate('~',80,seed=20261225)
    assert (other/'poem.txt').read_text()==ritual+'\n'
    if not extra: Path('poem.txt').write_text(ritual+'\n')
    poems=[]
    for seed in range(960001,960097):
        poems.append(m.generate('~',80,temperature=0.85,seed=seed))
        if len(poems)%24==0:record('regenerated',len(poems))
    ph=hashlib.sha256(''.join(poems).encode()).hexdigest()
    assert ph in (other/'output.txt').read_text()
    ids=t.tensor([m.encode(p)[:80] for p in poems]); assert ids.shape==(96,80) and not (ids==1).any()
    stress=t.randperm(len(m.vocab),generator=rng(967000)).view(-1,128)
    record('~ seed=960001..960096 temperature=0.85 poems=96',ids.numel(),'positions',ids.unique().numel(),'observed IDs', ph,'stress size',tuple(stress.shape))
    # KL is calculated with the library rather than an explicit sum of p * log ratios.
    chunks=ids.chunk(16); ref=[m.forward(z) for z in chunks]; sref=m.forward(stress)
    for q in ref+[sref]:assert (q.exp().sum(-1)-1).abs().max()<2e-14 and q.size(-1)==384
    def distance(a,b):return t.nn.functional.kl_div(b,a,reduction='none',log_target=True).sum(-1)
    if not extra:
        # Read actual head weights and activations from the stock cache. Check local energy via projecting OUTPUTS, not input scores.
        cache={}; lp=m.forward(ids,cache=cache); assert (lp-t.cat(ref)).abs().max()<1e-11
        by={k:[] for k in keys}
        for row in readtable('spectra'):by[row['matrix']].append(float(row['local_share']))
        worst=0.; seen=set()
        def audit(k,out):
            nonlocal worst
            axis=fac[k].U if k.startswith('output.') else fac[k].Vh.T
            energy=(out.flatten(0,1)@axis).square().sum(0)/out.square().sum()
            d=float((energy-t.tensor(by[k])).abs().max()); worst=max(d,worst);seen.add(k)
            if k=='layers.1.first':record(k,'unrectified output fraction mode 1',f'{energy[0]:.7f}')
        x=m.embed[ids]
        audit('input.word',w['input.word'].T[ids]); audit('input.meaning',(w['input.meaning']@w['descriptors']).T[ids])
        for i in range(m.c['layers']):
            lk='layers.'+str(i); h=rms_norm(x); residual=[]
            for j in range(m.c['heads']):
                n=f'{lk}.heads.{j}'; maps={c:h@w[n+'.'+c].T for c in 'qkv'}
                for c,y in maps.items():audit(n+'.'+c,y)
                y=(cache[n]@maps['v'])@w[n+'.o'].T; audit(n+'.o',y); residual.append(y)
            x=x+sum(residual); first=rms_norm(x)@w[lk+'.first'].T; audit(lk+'.first',first)
            assert (cache[lk+'.mlp']-first.relu()).abs().max()<1e-11
            second=cache[lk+'.mlp']@w[lk+'.second'].T; audit(lk+'.second',second); x=x+second
        x=rms_norm(x)
        for k in ['output.meaning','output.word','pointer.q','pointer.k']:audit(k,x@(w[k] if k.startswith('output.') else w[k].T))
        assert worst<2e-10 and seen==set(keys)
        record('local energy via actual projections all ranks max diff',worst)
        # Direct least-norm solution of [W M] [I; D] = C using an SVD pseudoinverse, no normal equations.
        D=w['descriptors']; A=t.cat([t.eye(D.size(1)),D]); inv=t.linalg.pinv(A); changes={}; origmass=0.; projmass=0.
        for side,C in [('input',m.embed.T),('output',m.unembed.T)]:
            x=C@inv; names=[side+'.word',side+'.meaning']; w0=t.cat([w[k] for k in names],1)
            changes.update(zip(names,x.split([384,128],1)))
            before=w0.square().sum().item(); after=x.square().sum().item(); origmass+=before; projmass+=after
            record('gauge via pinv',side,f'{(1-after/before)*100:.6f}%', 'residual',float((x@A-C).abs().max()))
        alt=Daughter(w|changes,config); err=max([float((alt.forward(z)-p).abs().max()) for z,p in zip(chunks,ref)]+[float((alt.forward(stress)-sref).abs().max())]); assert err<1e-9
        record('gauge dimension',2*(A.size(0)-int(t.linalg.matrix_rank(A)))*128, 'removed',f'{100*(1-projmass/origmass):.6f}%','alternative pinv logp error',err)
        # Also check the original's roundoff claim with its declared algebra, not the pinv.
        for side in ('input','output'):
            u=side+'.word'; v=side+'.meaning'; b=(w[v]-w[u]@D.T)@t.linalg.inv(t.eye(128)+D@D.T)
            changes[u]=w[u]+b@D; changes[v]=w[v]-b
        alt=Daughter(w|changes,config); err=max((alt.forward(stress)-sref).abs().max().item(),*(float((alt.forward(z)-m.forward(z)).abs().max()) for z in ids.split(12)))
        record('original projection and batch size max abs logp',f'{err:.3e}'); assert err<1e-9
    pc={(d['matrix'],d['cut']):t.tensor([float(d[str(i)]) for i in range(960001,960097)]) for d in readtable('poem_costs')}
    cuts={(d['matrix'],d['cut']):d for d in readtable('cuts')}
    boot=t.randint(96,(2000,96),generator=rng(968000)); checkerr=0.; checked=set(); m0=sum(w[k].square().sum().item() for k in keys)
    def evaluate(k,label,mods,withstress=False):
        nonlocal checkerr
        edited=Daughter(w|mods,config)
        d=t.cat([distance(b,edited.forward(z)) for z,b in zip(chunks,ref)])
        assert d.isfinite().all() and d.min()>-1e-11
        pp=d.mean(dim=1); mu=float(pp.mean()); row=cuts[k,label]
        iv=t.quantile(pp[boot].mean(1),t.tensor([.025,.975])).tolist()
        info=[mu,*iv,pp[:48].mean().item(),pp[48:].mean().item(),*t.quantile(d,t.tensor([.95,.99,1.])).tolist()]
        names='mean lo95 hi95 first last p95 p99 max'.split()
        if withstress:
            st=float(distance(sref,edited.forward(stress)).mean());info.append(st);names.append('stress')
        error=max((pp-pc[k,label]).abs().max().item(),*(abs(a-float(row[name])) for name,a in zip(names,info)))
        assert error<1e-10,(k,label,error,mu,row)
        checkerr=max(checkerr,error);checked.add((k,label))
        if k=='ALL':
            loss=100*(1-sum(v.square().sum().item() for v in mods.values())/m0)
            record('JOINT',label,'modes',len(keys)*int(label[4:]),'loss%',f'{loss:.6f}',f'KL {mu:.9f} CI95 [{iv[0]:.9f}, {iv[1]:.9f}] worst {d.max():.9f} stress {st:.9f}')
        return mu
    if not extra:
        for count in [32,16,48,1,4,8,64]:evaluate('ALL','last'+str(count),{k:drop(k,slice(-count,None)) for k in keys},True)
        tails={k:evaluate(k,'last32',{k:drop(k,slice(-32,None))},True) for k in keys}
        record('all single tails replayed; highest',max(tails,key=tails.get),f'{max(tails.values()):.9f}')
    def scramble(k,idx):
        g=rng(970000+idx); tail=w[k]-drop(k,slice(-32,None)); a,b=tail.shape; eq=[]
        for j in range(8):
            row=t.randperm(a,generator=g); col=t.randperm(b,generator=g)
            sr=t.empty(a,1).bernoulli_(.5,generator=g)*2-1; sc=t.empty(1,b).bernoulli_(.5,generator=g)*2-1
            perturb=tail[row[:,None],col[None,:]]*(sr@sc)
            assert (t.linalg.svdvals(perturb)[:32]-fac[k].S[-32:]).abs().max()<1e-10
            eq.append(evaluate(k,f'equal_spectrum{j}',{k:w[k]-perturb}))
        return statistics.median(eq)
    example='layers.0.heads.0.o'
    if not extra:
        h3=[]
        for k in [example]+[s for s in keys if s!=example]:
            i=keys.index(k); g=rng(969000+i)
            random=[evaluate(k,f'random{j}',{k:drop(k,t.randperm(128,generator=g)[:32])}) for j in range(8)]
            med=statistics.median(random); ok=tails[k]<=.001 and tails[k]<=med/4 and med>.001
            if ok:h3.append(k)
            record(k,'H3',int(ok),'tail',f'{tails[k]:.9f}','random8 median',f'{med:.9f}')
            if k==example:
                top=evaluate(k,'first32',{k:drop(k,slice(32))}); eq=scramble(k,i)
                record(k,'leading',f'{top:.9f}','scrambled',f'{eq:.9f}')
        record('H3',f'{len(h3)}/{len(keys)}','misses',[k for k in keys if k not in h3])
    else:
        for i,k in enumerate(keys):
            bands=[evaluate(k,f'{p+1}:{p+16}',{k:drop(k,slice(p,p+16))}) for p in range(0,128,16)]
            assert min(bands)==bands[-1]
            if k!=example:
                evaluate(k,'first32',{k:drop(k,slice(32))}); assert scramble(k,i)>float(cuts[k,'last32']['mean'])
            record('additional replays match',k)
    record('KL rows replayed',len(checked),'each per poem + summary max delta',checkerr,'extra',extra)
    assert all(t.equal(backup[k],v) for k,v in w.items()); gate(); record('intervention replay PASS')
if __name__=='__main__':
    with open('output.txt','a',buffering=1) as handle:
        sys.stdout=handle
        try:run('--extra' in sys.argv)
        except Exception:traceback.print_exc(file=handle);raise
