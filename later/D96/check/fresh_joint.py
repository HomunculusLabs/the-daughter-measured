"""Independent D96-v replay. Compute deleted subspaces through left Gram eigensystems.
No imports from D96. Read logged artifacts only for comparison. All tensors in memory.
"""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, math, os, time, statistics, traceback
from pathlib import Path
start=time.monotonic()
base=Path.cwd()
assert Path(__file__).resolve().parent==base and base.name=='20261225-burn-D96-v'
ref=base.parent/'20261225-burn-D96'
sys.path.insert(0, str(base.parents[1]/'tools'))
import torch as t
from common import load,WDIR,Daughter
O=(ref/'output.txt').read_text()
fn=Path(WDIR)/'model.safetensors'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
wt='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='3fc29ef92613b3b5d4f03d6315504434f2729a1b0393d5732cd83ebb77c29e07'

def check():
    assert sha(fn)==wt and sha('PREREG.md')==reg
    print('weights SHA-256',sha(fn),'verifier plan',sha('PREREG.md'))

def read(name):
    with (ref/(name+'.tsv')).open() as f: return list(csv.DictReader(f,delimiter='\t'))

def generator(seed): return t.Generator().manual_seed(seed)
def sign(size,rng): return t.empty(size).bernoulli_(.5,generator=rng)*2-1

def init():
    check()
    t.set_default_dtype(t.float64); t.set_num_interop_threads(1); t.set_grad_enabled(False)
    try: model=load(threads=1)
    except Exception as exc:
        print('blocked: model load failure',repr(exc)); raise
    assert t.get_num_threads()==1 and all(v.dtype==t.float64 and v.device.type=='cpu' for v in model.W.values())
    print('torch',t.__version__,'CPU threads',t.get_num_threads(),'nice',os.nice(0))
    return model

def tick(*args): print(f'{time.monotonic()-start:.1f}s',*args,flush=True)

def remade(model,edits):
    return Daughter(model.W|edits,dict(vocab=model.vocab,config=model.c))

def local(model,x,us,projections):
    # Split the actual *outputs* into orthogonal coordinates. Use the stock attention/MLP cache.
    W=model.W; cache={}; orig=model.forward(x,cache); n,tok=x.shape
    def norm(z):return z/t.sqrt(1.e-6+(z*z).mean(-1,keepdim=True))
    def record(k,y):
        if k.startswith('output.'):
            basis=W[k].T@us[k]; basis=basis/t.linalg.vector_norm(basis,dim=0)
        else: basis=us[k]
        comp=(y.reshape(-1,y.size(-1))@basis).square().sum(0)
        assert abs(float(comp.sum()/y.square().sum())-1)<1e-10
        projections[k]=comp/comp.sum()
    wpart=W['input.word'].T[x]; mpart=W['descriptors'].T[x]@W['input.meaning'].T
    record('input.word',wpart);record('input.meaning',mpart)
    z=wpart+mpart
    for lay in range(2):
        prefix=f'layers.{lay}.'; h=norm(z)
        for j in range(2):
            head=prefix+'heads.'+str(j); vals={}
            for kind in 'qvk':
                k=head+'.'+kind; vals[kind]=h@W[k].T;record(k,vals[kind])
            output=cache[head]@vals['v']@W[head+'.o'].T
            record(head+'.o',output); z=z+output
        pre=norm(z)@W[prefix+'first'].T;record(prefix+'first',pre)
        assert (pre.clamp_min(0)-cache[prefix+'mlp']).abs().max()<1e-10
        post=pre.clamp_min(0)@W[prefix+'second'].T; record(prefix+'second',post); z=z+post
    z=norm(z)
    for k in ['pointer.q','pointer.k']:record(k,z@W[k].T)
    for k in ['output.word','output.meaning']:record(k,z@W[k])
    return orig

def gauge(m,inputs,lps):
    # Orthogonal projection via reduced QR of a stacked null basis for the concatenated matrices [M W].
    d=m.W['descriptors']; q=t.linalg.qr(t.cat([t.eye(d.size(0)),-d.T])).Q
    ed={}; original_edits={}; total=0.; dropped=0.; directions=0
    for num,k in enumerate(['input','output']):
        mw=k+'.meaning'; ww=k+'.word'; a=m.W[mw]; b=m.W[ww]
        raw=t.cat([a,b],dim=1); reduced=raw-(raw@q)@q.T
        ed[mw],ed[ww]=reduced.split([a.size(1),b.size(1)],1)
        assert (ed[mw]-ed[ww]@d.T).abs().max()<1.e-12
        assert (ed[ww]-b+(ed[mw]-a)@d).abs().max()<1.e-12
        delta=(a-b@d.T)@t.linalg.inv(t.eye(128)+d@d.T)
        original_edits[mw]=a-delta; original_edits[ww]=b+delta@d
        assert all((original_edits[u]-ed[u]).abs().max()<1.e-12 for u in ed)
        s=float(raw.square().sum()); lost=s-float(reduced.square().sum()); total+=s;dropped+=lost
        directions+=a.size(0)*q.size(1); rng=generator(966000+num)
        null=[]
        for _ in range(1999):
            shifted=b.index_select(1,t.randperm(b.size(1),generator=rng))
            null.append(float((t.cat([a,shifted],1)@q).square().sum())/s)
        p=(1+sum(v<=lost/s for v in null))/(1+len(null))
        line=f'GAUGE {k} removed_pct={100*lost/s:.6f} shuffled_median={100*statistics.median(null):.6f} pLow={p:.6f}'
        print(line); assert all(j.split('=')[1] in O for j in line.split()[2:])
    print('Gauge dimensions',directions,f'joint_loss={100*dropped/total:.6f}%')
    for lab,edit in [('orthogonal QR',ed),('literal source formula',original_edits)]:
        revised=remade(m,edit); gaps=[]
        for data,original in zip(inputs,lps):
            pred=t.cat([revised.forward(u) for u in data.split(12)])
            gaps.append(float((pred-original).abs().max()))
        print(lab,'max absolute raw logp diff',f'{max(gaps):.3e}',gaps)
        assert max(gaps)<1e-9
    tick('Gauge OK')

def main():
    m=init(); W=m.W; backup={k:v.clone() for k,v in W.items()}
    keys=[a['matrix'] for a in read('atlas')];assert len(keys)==26 and set(keys)==set(W)-{'position.0','position.1','position.2','bias','descriptors'}
    Us={}; power={}
    for k in keys:
        e,u=t.linalg.eigh(W[k]@W[k].T)
        assert (e>0).all()
        Us[k]=u.flip(1);power[k]=e.flip(0)
    def project(k,drop):
        # Only order of subspaces matters. Keep complement applied left to stored weights.
        mask=t.ones(len(power[k]),dtype=t.bool); mask[drop]=False; z=Us[k][:,mask]
        return z@(z.T@W[k])
    ritual=m.generate('~',80,temperature=0.85,seed=20261225)+'\n'
    assert ritual==(ref/'poem.txt').read_text()
    if Path('poem.txt').exists():assert ritual==Path('poem.txt').read_text()
    else: Path('poem.txt').write_text(ritual)
    print('Ritual stock poem matches seed=20261225')
    poems=[m.generate('~',n=80,temperature=.85,seed=sd) for sd in range(960001,960097)]
    assert all(len(p)==81 and p.startswith('~') and '＊' not in p for p in poems)
    ids=t.tensor([m.encode(p)[:80] for p in poems]); digest=hashlib.sha256(''.join(poems).encode()).hexdigest()
    assert digest in O and ids.numel()==7680
    tick('96 poems seeds 960001..960096 temperature 0.85, inputs',ids.shape,ids.numel(),'concat',digest)
    stress=t.randperm(384,generator=generator(967000)).view(-1,128)
    assert len(stress.unique())==384
    def forward(net,data): return t.cat([net.forward(part) for part in data.split(12)])
    refp=forward(m,ids); refs=forward(m,stress); reference=refp.exp(); reference_stress=refs.exp()
    assert refp.shape==(96,80,384) and float((reference.sum(-1)-1).abs().max())<1.e-12
    loc={}; l=local(m,ids,Us,loc)
    assert set(loc)==set(keys) and (l-refp).abs().max()<1e-10
    diff=max(abs(float(loc[row['matrix']][int(row['rank1'])-1])-float(row['local_share'])) for row in read('spectra'))
    print(f'local projected outputs: max share error {diff:.3e} layer 1 first preactivation leading share {loc["layers.1.first"][0]:.7f}')
    assert diff<1e-9
    gauge(m,[ids,stress],[refp,refs])
    idx=t.randint(96,size=(2000,96),generator=generator(968000))
    archive={(r['matrix'],r['cut']):r for r in read('cuts')}
    pc={(r['matrix'],r['cut']):t.tensor([float(r[str(i)]) for i in range(960001,960097)]) for r in read('poem_costs')}
    assert len(archive)==len(pc)==683 and archive.keys()==pc.keys()
    def summary(by_poem):
        boot=t.quantile(by_poem[idx].mean(1),t.tensor([.025,.975]))
        return [float(v) for v in [by_poem.mean(),*boot,by_poem[:48].mean(),by_poem[48:].mean()]]
    def archived(k,c):return float(archive[k,c]['mean'])
    fields=['mean','lo95','hi95','first','last']
    err=max(abs(v-float(archive[k][label])) for k,values in pc.items() for label,v in zip(fields,summary(values)))
    tick('All per-poem means / halves / 2000 bootstrap intervals recomputed:',len(pc),'max delta',err); assert err<1.e-12
    def controls(k):
        tail=archived(k,'last32'); medians=[statistics.median(archived(k,f'{p}{i}') for i in range(8)) for p in ('random','equal_spectrum')]
        bands=[archived(k,f'{j+1}:{j+16}') for j in range(0,128,16)]; rand,eq=medians
        return (tail<=.001 and tail*4<=rand and rand>.001, tail<=.001, tail*4<=rand,rand>.001,tail<eq,bands[-1]<min(bands[:-1]),archived(k,'first32')>.001)
    stats=[controls(k) for k in keys];print('H3 via saved costs: pass, absolute, relative, control, matched spectrum, cheapest last band, leading power', [sum(v) for v in zip(*stats)])
    print('H3 misses:',[k for k in keys if not controls(k)[0]])
    logerr=0.; vecerr=0.; measured={}
    def evalcut(k,c,edits):
        nonlocal logerr,vecerr
        obj=remade(m,edits);lp=forward(obj,ids)
        score=((refp-lp)*reference).sum(-1); vec=score.mean(-1)
        assert score.min()>-1.e-10 and t.isfinite(lp).all()
        values=summary(vec)+[float(u) for u in t.quantile(score,t.tensor([.95,.99,1.]))]
        record=dict(zip(fields+['p95','p99','max'],values))
        row=archive[k,c]; assert (k,c) not in measured
        if row['stress']:
            record['stress']=float(((refs-forward(obj,stress))*reference_stress).sum(-1).mean())
        gap=max(abs(float(row[j])-v) for j,v in record.items()); maxv=float((vec-pc[k,c]).abs().max())
        assert max(gap,maxv)<1.e-11,(k,c,gap,maxv)
        logerr=max(logerr,gap); vecerr=max(vecerr,maxv); measured[k,c]=record['mean']
        return record
    total=sum(v.sum() for v in power.values())
    for r in (32,16,48,1,4,8,64):
        res=evalcut('ALL',f'last{r}',{k:project(k,slice(-r,None)) for k in keys})
        pct=100*sum(v[-r:].sum() for v in power.values())/total
        tick(f'JOINT last={r} modes={r*len(keys)} weightF2_pct={pct:.6f}',*(f'{j}={v:.9f}' for j,v in res.items()))
    for k in keys:
        rec=evalcut(k,'last32',{k:project(k,slice(-32,None))})
        print(f"{k} tail={rec['mean']:.9f} stress={rec['stress']:.9f}")
    tick('All main cuts, max summary error',logerr,'max individual poem error',vecerr)
    check()
    # Direct rerun of controls. Do key cases before the rest; compare every poem.
    priority=['layers.0.heads.0.o']+[k for k in keys if not controls(k)[0]]
    order=priority+[k for k in keys if k not in priority]
    for k in order:
        i=keys.index(k); rgen=generator(969000+i); egen=generator(970000+i)
        tail=W[k]-project(k,slice(-32,None)); rows,cols=tail.shape
        for j in range(8):
            remove=t.randperm(128,generator=rgen)[:32]
            evalcut(k,'random'+str(j),{k:project(k,remove)})
            pr=t.randperm(rows,generator=egen); pcx=t.randperm(cols,generator=egen)
            new=tail.index_select(0,pr).index_select(1,pcx)*sign((rows,1),egen)*sign((1,cols),egen)
            assert float((t.linalg.svdvals(new)[:32]**2-power[k][-32:]).abs().max())<1.e-10
            evalcut(k,'equal_spectrum'+str(j),{k:W[k]-new})
        rnd,eq=(statistics.median(measured[k,f'{lab}{j}'] for j in range(8)) for lab in ('random','equal_spectrum'))
        score=measured[k,'last32'];ok=(score<=.001 and score<=rnd/4 and rnd>.001)
        assert ok==controls(k)[0] and score<eq
        tick(k,f'random32={rnd:.9f} equal32={eq:.9f} tail={score:.9f} H3={ok}')
    for k in order:
        first=evalcut(k,'first32',{k:project(k,slice(0,32))})['mean']
        bands=[evalcut(k,f'{j+1}:{j+16}',{k:project(k,slice(j,j+16))})['mean'] for j in range(0,128,16)]
        assert bands[-1]<min(bands[:-1]) and first>.001
        tick(k,f'first32={first:.9f} cheapest16={bands[-1]:.9f}')
    assert measured.keys()==archive.keys()
    assert all(t.equal(backup[k],W[k]) for k in W) and t.equal(forward(m,ids),refp)
    tick('Compared all',len(measured),'cuts with stock forward; max summary error',logerr,'max individual poem error',vecerr)
    check();tick('Fresh intervention gates PASS')

if __name__=='__main__':
    with open('fresh_joint.log','w',buffering=1) as sys.stdout:
        try: main()
        except Exception:
            traceback.print_exc(file=sys.stdout); raise
