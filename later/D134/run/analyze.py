"""D134: targeted int8 scales. Run in this directory with campaign dpy analyze.py.
All packs live in RAM. D86 sampling/gates and D86-v projection caching adapted here;
no imports from prior runs or reads of their results are needed for the experiment.
"""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
os.environ['TMPDIR'] = os.environ['XDG_CACHE_HOME'] = str(HERE)
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import hashlib, json, math, time, traceback, gzip, io, csv
from datetime import datetime
from array import array
import torch as t
from common import WDIR, ROOT, load, Daughter
from daughter import rms_norm

WT = Path(WDIR) / 'model.safetensors'
WPIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PPIN = '70832878f277f1bf6d1e93a7d444cc8730f311b67e5b8df2e9a952091e6a0125'
F, D = t.float32, t.float64
N, M, L, V, B, REPS = 2048, 1024, 80, 384, 128, 2000
SEED, TEMP, SA, SB = 134270000, 0.85, 1342701, 1342702
ARMS = ('stock','T8m','G8m','D32','I32','O32','Rest','Tag32','Sound32','Tag96','Row','Split')
DESC = 'descriptors'
SINGLE = {'D32': DESC, 'I32': 'input.word', 'O32': 'output.word'}
BAR = (0.010, 0.020, 0.015, 0.10, 0.20, 0.015)
METRICS = ('TV', 'KL', 'distinct', '愛你', 'marks', 'closure')
START = time.monotonic()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*args): print(*args, file=OUT, flush=True)
def stage(s):
    text = f'{datetime.now().astimezone().isoformat()} elapsed={time.monotonic()-START:.2f}s {s}'
    print(text,flush=True); log(text)
def gate(s,cond):
    log('GATE', 'PASS' if cond else 'FAIL', s)
    if not cond: raise AssertionError(s)

def planning():
    # D86/output.txt lines 171-176 (reported estimates and CIs, not new measurements).
    old = [(0.00912517697,0.00907702176,0.009172911), (0.0274404443,0.0272288674,0.0276469098),
           (0.001403036,-0.00079129376,0.00369309051),(-0.009765625,-0.0397949219,0.0207580566),
           (-0.0529785156,-0.0966918945,-0.00585327148),(-0.0013608339,-0.00422299979,0.00168992669)]
    log('PLANNING only: D86 T8m first-order halfwidth at half n (prior n law=2048 free=4096); not new data')
    for m,(est,lo,hi),bar in zip(METRICS,old,BAR):
        log(f'PLAN {m} expected_halfwidth={(hi-lo)/2*math.sqrt(2):.7f} prior_gap_to_bar={abs(bar-abs(est)):.7f}')

# -------- Quantize and actually unpack each in-memory payload. --------
def encode(x, width=None, fixed=None):
    if width: assert x.shape[1]%width == 0
    g = x.reshape(-1, width or x.numel())
    if fixed is None:
        s = g.abs().amax(1,keepdim=True)/127
        s[s==0] = 1.
    else:
        s = fixed.reshape(1,1)
    assert s.dtype == F and (s>0).all() and t.isfinite(s).all()
    codes = (g/s).round_().clamp_(-127,127).to(t.int8)
    assert codes.min() >= -127 and codes.max() <= 127
    z = codes.float()*s
    assert ((z-g).abs() <= 0.5001*s).all() and t.isfinite(z).all()
    return z.view_as(x), codes.nbytes, s.nbytes

def pack(x,k,a):
    if k==DESC and a in ('Tag32','Sound32','Tag96','Split'):
        # Partial upgrades retain the original global scale on the untouched part.
        # Only its one scalar is charged, and no untouched-region scale is refit.
        base = x.abs().max()/127
        if a=='Split': ix = [(None,None),(None,None)]
        elif a=='Sound32': ix = [(None,base),(32,None)]
        else: ix = [(96 if a=='Tag96' else 32,None),(None,base)]
        p = [encode(v,*spec) for v,spec in zip((x[:96],x[96:]),ix)]
        return t.cat([item[0] for item in p]), sum(item[1] for item in p), sum(item[2] for item in p)
    block = a=='G8m' or (a=='Rest' and k!=DESC) or SINGLE.get(a)==k
    return encode(x,32 if block else V if a=='Row' and k==DESC else None)

def check_anchor(x,block):
    # Alternate group layout and scale calculation for T8m/G8m.
    y = x.unflatten(1,(-1,32)) if block else x.flatten()
    hi = t.maximum(y.max(-1,keepdim=True).values,-y.min(-1,keepdim=True).values)
    scale = t.where(hi==0,1.,hi/127.)
    return ((y/scale).round()*scale).reshape_as(x)

def build(stock, cfg):
    w = stock.W
    gate('stock CPU float64, exact float32 round trip, finite', all(v.dtype==D and v.device.type=='cpu' and t.equal(v,v.float().double()) and t.isfinite(v).all() for v in w.values()))
    gate('verified identical bias rows; one row coded and broadcast',t.equal(w['bias'],w['bias'][:1].expand_as(w['bias'])))
    gate('paired target shape 128 x 384, tags 0–95, sound 96–127',all(w[k].shape==(128,384) for k in SINGLE.values()))
    pos = [k for k in w if k.startswith('position.')]
    nmask=0
    cleared = dict(w)
    for k in pos:
        ix = t.ones_like(w[k],dtype=t.bool).triu(1)
        assert (w[k][ix]==-100000).all()
        nmask+=int(ix.sum()); cleared[k]=w[k].tril()
    q = t.arange(V).reshape(-1,cfg['config']['period'])
    gap=(stock.forward(q)-Daughter(cleared,cfg,dtype=D).forward(q)).abs().max().item()
    gate(f'-100000 strictly future cells={nmask} cleared in {len(pos)} matrices, explicit causal mask; {len(q)} full windows max logP change={gap:g}',gap==0 and len(pos)==3)
    raw={k:(v[:1] if k=='bias' else v).float() for k,v in cleared.items()}
    d = raw[DESC]
    log(f'SOURCE tensors={len(raw)} scalars_stored_with_single_bias={sum(x.numel() for x in raw.values())} descriptor_rows={len(d)} tag_rows=96 sound_rows=32 characters={V}')
    for region,v in [('all',d),('tags',d[:96]),('sound',d[96:])]:
        mx = v.abs().amax(1)
        log(f'RANGES {region} min_row_absmax={mx.min():.8f} max_row_absmax={mx.max():.8f} regional_step={mx.max()/127:.9f} rows={len(v)}')
    models={'stock':stock}; sizes={}; code_sizes={}; scale_sizes={}
    for a in ARMS[1:]:
        dw={}; cb=sb=0
        for k,x in raw.items():
            z,b,s=pack(x,k,a)
            if a in ('T8m','G8m'): assert t.equal(z,check_anchor(x,a=='G8m'))
            assert z.dtype==F and b==x.numel() and s%4==0
            dw[k]=z.expand_as(w[k]).contiguous(); cb+=b; sb+=s
        models[a]=Daughter(dw,cfg,dtype=F)
        sizes[a]=cb+sb; code_sizes[a]=cb; scale_sizes[a]=sb
    gate('independently checked T8m/G8m decoded tensors; all finite, within half-step and signed int8; D86 byte anchors',sizes['T8m']==590332 and sizes['G8m']==663984 and len(set(code_sizes.values()))==1)
    for a in ARMS[1:]:
        delta=sizes[a]-sizes['T8m']; saving=sizes['G8m']-sizes[a]
        da=models[a].W[DESC]
        err=da.double()-d.double()
        log(f'PACK {a} codes={code_sizes[a]} scales={scale_sizes[a]//4} scale_bytes={scale_sizes[a]} payload={sizes[a]} extra_scales={delta//4} extra_bytes={delta} saving_vs_G8m={saving} saving_pct={100*saving/sizes["G8m"]:.4f}%')
        log(f'ERROR {a} tag_RMSE={err[:96].square().mean().sqrt():.9f} sound_RMSE={err[96:].square().mean().sqrt():.9f} diff_tag_vs_T8m={int((da[:96]!=models["T8m"].W[DESC][:96]).sum())} diff_sound_vs_T8m={int((da[96:]!=models["T8m"].W[DESC][96:]).sum())}')
    for a in ARMS[3:]:
        for k,z in models[a].W.items():
            base=models['T8m'].W[k]; fine=models['G8m'].W[k]
            if a=='Rest': target=base if k==DESC else fine
            elif a in SINGLE: target=fine if k==SINGLE[a] else base
            elif k!=DESC: target=base
            elif a=='Tag32': target=t.cat((fine[:96],base[96:]))
            elif a=='Sound32': target=t.cat((base[:96],fine[96:]))
            elif a=='Tag96':
                assert t.equal(z[96:],base[96:]); continue
            else: continue
            assert t.equal(z,target),(a,k)
    gate('untouched tensors and rows identical to T8m; 32-entry upgrades identical to G8m',True)
    gate('D32 I32 O32 equal payload; Tag96 Sound32 equal payload; Row and Split scale counts',sizes['D32']==sizes['I32']==sizes['O32']==596472 and sizes['Tag96']==sizes['Sound32']==591868 and sizes['Tag32']==594940 and sizes['Row']==590840 and sizes['Split']==590336 and sizes['Rest']==657844)
    return models,sizes

# -------- D86 coupled free sampler (fused KV projections as in D86-v). --------
def prob(lp):
    x = lp/TEMP
    x[...,1] = -t.inf
    return x.softmax(-1).double()

def races(i):
    e=t.empty(B,L,V,dtype=D)
    for j in range(B):
        e[j].exponential_(generator=t.Generator().manual_seed(SEED+i+j))
    assert e.min()>0 and t.isfinite(e).all()
    return e

class Writer:
    def __init__(self,model):
        self.model=model; w=model.W
        self.proj=[t.cat([w[f'layers.{l}.heads.{h}.{x}'] for h in range(2) for x in 'qkv']).T.contiguous() for l in range(2)]
        self.lut=rms_norm(model.embed)@self.proj[0]
        self.last=t.cat((model.unembed,w['pointer.q'],w['pointer.k'])).T.contiguous()
    def run(self,e,check):
        m=self.model; w=m.W
        ids=t.zeros(B,L+1,dtype=t.long)
        key=t.zeros(5,B,L+1,128,dtype=m.embed.dtype)
        val=t.empty(4,B,L,128,dtype=m.embed.dtype)
        cached=[]
        def scores(n,tab,q,k):
            key[n,:,j+1,:64]=k[:,:64]
            key[n,:,j,64:]=k[:,64:]
            s=t.bmm(key[n,:,:end],q.unsqueeze(-1)).squeeze(-1)/math.sqrt(128)
            return s + w[f'position.{tab}'][j,:end]
        for j in range(L):
            end=j+1; tok=ids[:,j]; x=m.embed[tok]
            for l in (0,1):
                proj = self.lut[tok] if l==0 else rms_norm(x)@self.proj[1]
                chunks=proj.chunk(6,-1); updates=[]
                for h in (0,1):
                    n=2*l+h
                    q,k,v=chunks[3*h:3*h+3]
                    a=scores(n,h,q,k).softmax(-1)
                    val[n,:,j]=v
                    y=t.bmm(a.unsqueeze(1),val[n,:,:end]).squeeze(1)
                    updates.append(y@w[f'layers.{l}.heads.{h}.o'].T)
                x=x+(updates[0]+updates[1])
                x=x+(rms_norm(x)@w[f'layers.{l}.first'].T).relu_()@w[f'layers.{l}.second'].T
            voc,q,k=(rms_norm(x)@self.last).split([V,128,128],-1)
            both=t.cat((voc+w['bias'][j],scores(4,2,q,k)),-1).softmax(-1)
            # As in daughter.py, sum copies before adding to vocabulary.
            copies=t.zeros_like(voc).scatter_add_(1,ids[:,:end],both[:,V:])
            lp=(both[:,:V]+copies).log_()
            if check: cached.append(lp)
            ids[:,end]=(prob(lp)/e[:,j]).argmax(-1)
        return ids,t.stack(cached,1) if check else None

def law(m,ids):
    p=prob(m.forward(ids))
    assert t.isfinite(p).all() and not p[...,1].any() and t.count_nonzero(p)==ids.numel()*(V-1)
    return p/p.sum(-1,keepdim=True)

def distances(p,q):
    d=p-q
    tv=0.5*d.abs().sum(-1).mean(-1)
    # Generalized forward KL on normalized laws; drop the masked 0/0 explicitly.
    den=q.clone(); den[...,1]=1
    kl=(p*(d/den).log1p()-d).sum((-2,-1))
    assert t.isfinite(kl).all() and kl.min()>=-1e-15
    return t.stack((tv,kl),1)

def prefix(x,y): return (x==y).long().cumprod(-1).sum(-1)

def reconcile(m,a,x,e,i,need,reason):
    # A direct parallel rescore gives the right first divergent draw. Fix that
    # draw and re-evaluate the remaining suffix until every step agrees.
    for r in t.where(need)[0].tolist():
        log('DIRECT RECONCILE',a,SEED+i+r,reason)
        for _ in range(L+1):
            direct=(prob(m.forward(x[r:r+1,:L]))[0]/e[r]).argmax(-1)
            bad=t.where(direct!=x[r,1:])[0]
            if not len(bad): break
            j=int(bad[0]); x[r,j+1]=direct[j]
        else: raise AssertionError('unreconciled direct race')
    return int(need.sum())

def sample(models):
    writers={a:Writer(m) for a,m in models.items()}
    pages={a:t.empty(N,L+1,dtype=t.long) for a in ARMS}
    stats={a:t.empty(M,2,dtype=D) for a in ARMS}
    fixes=0; first_diff=0
    for i in range(0,N,B):
        e=races(i); stock=pages['stock'][i:i+B]; ref=None
        for a,m in models.items():
            ids,cached=writers[a].run(e,i==0)
            x=pages[a][i:i+B]; x.copy_(ids)
            if i==0:
                direct=m.forward(x[:,:L]); err=float((direct-cached).abs().max())
                drift=((prob(direct)/e).argmax(-1)!=x[:,1:])
                gate(f'{a} KV vs direct on {B*L} steps max_abs_logP={err:.10g} raw_choice_mismatches={int(drift.sum())}',err < (1e-10 if a=='stock' else 1e-4))
                if drift.any():
                    fixes+=reconcile(m,a,x,e,i,drift.any(-1),'batch')
                    assert t.equal((prob(m.forward(x[:,:L]))/e).argmax(-1),x[:,1:])
                if a=='stock':
                    ok=sum(m.generate('~',L,temperature=TEMP,seed=SEED+j)==m.decode(x[j].tolist()) for j in range(0,B,16))
                    gate(f'stock generate() matched {ok}/8',ok==8)
            assert x[:,0].eq(0).all() and not x.eq(1).any() and x.min()>=0 and x.max()<V
            if i<M:
                q=law(m,stock[:,:L]); target=stock[:,1:]
                direct_prefix=prefix((q/e).argmax(-1),target)
                diff=direct_prefix!=prefix(x[:,1:],target)
                if diff.any():
                    first_diff+=int(diff.sum()); fixes+=reconcile(m,a,x,e,i,diff,'stock_prefix')
                    if a=='stock': raise AssertionError('stock page must be recomputed')
                    assert t.equal(direct_prefix,prefix(x[:,1:],target))
                if a=='stock': ref=q
                res=distances(ref,q)
                if i==0:
                    clean=q.clone(); clean[...,1]=1
                    other=ref.clone(); other[...,1]=1
                    plain=(ref*(other.log()-clean.log())).sum((-2,-1))
                    assert (plain-res[:,1]).abs().max()<1e-11
                stats[a][i:i+B]=res
        if i==0 or (i+B)%256==0:
            stage(f'completed {i+B}/{N} paired free poems, {min(i+B,M)}/{M} fixed per arm')
    gate(f'all legal draws; finite distributions, positive off unknown; direct shared prefix checks={M*len(ARMS)}, initial deviations={first_diff}, total corrected poems={fixes}',True)
    gate('zero self-distance TV=0 KL=0; first-batch direct p log(p/q) vs stable KL max difference <1e-11',not stats['stock'].any())
    return pages,stats

# -------- Full poem statistics and paired intervals. --------
def habits(pages,idx):
    h={}
    for a,page in pages.items():
        x=page[:,1:]; left=x[:,:-1]; right=x[:,1:]
        pairs=(left*V+right).sort(-1).values
        distinct=1+(pairs[:,1:]!=pairs[:,:-1]).sum(-1)
        ani=((left==idx['愛']) & (right==idx['你'])).sum(-1)
        marks=x.eq(idx['~']).sum(-1)
        end=left==idx['。']; close=(end & right.eq(idx['~'])).sum(-1)
        common=prefix(x,pages['stock'][:,1:])
        h[a]=t.stack([distinct,ani,marks,close,end.sum(-1),common],1).double()
        checksum=hashlib.sha256(array('H',page.flatten().tolist()).tobytes()).hexdigest()
        log(f'PAGES {a} seed_order_including_prompt_uint16_native_sha256={checksum} closed={int(close.sum())}/{int(end.sum())} exact={int(common.eq(L).sum())}/{N}')
    return h

def receipt(stats,h):
    name='poem_stats.tsv.gz'
    with gzip.GzipFile(name,'wb',mtime=0) as z, io.TextIOWrapper(z,encoding='utf8',newline='') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n')
        wr.writerow(('arm','seed','distinct_count','愛你','marks','closed','eligible','same_prefix','mean_tv','seq_kl'))
        for a in ARMS:
            lawrows=stats[a].tolist()
            for i,row in enumerate(h[a].long().tolist()):
                wr.writerow((a,SEED+i,*row,*(lawrows[i] if i<M else ('',''))))
    log(name,'sha256='+sha(name))

def behavior(x):
    assert (x[...,4]>0).all()
    return t.stack((x[...,0]/(L-1),x[...,1],x[...,2],x[...,3]/x[...,4]),-1)

def bootstrap(x,seed):
    n=len(x); rng=t.Generator().manual_seed(seed)
    out=[]
    for _ in range(REPS//100):
        idx=t.randint(n,(100,n),generator=rng)
        counts=t.zeros(100,n,dtype=D).scatter_add_(1,idx,t.ones_like(idx,dtype=D))
        out.append(((counts@x.flatten(1))/n).view(100,*x.shape[1:]))
    return t.cat(out)

def interval(x): return t.quantile(x,t.tensor([.025,.975],dtype=D),dim=0)

def report(stats,h,sizes):
    lawdata=t.stack([stats[a] for a in ARMS],1)
    freedata=t.stack([h[a][:,:5] for a in ARMS],1)
    A=lawdata.mean(0); H=behavior(freedata.mean(0))
    mean=t.cat((A,H-H[:1]),1)
    a_boot=bootstrap(lawdata,SA); h_boot=behavior(bootstrap(freedata,SB))
    ci=interval(t.cat((a_boot,h_boot-h_boot[:,:1]),2))
    log('RESULTS estimates, pointwise 95% percentile intervals; habit differences are variant minus stock')
    outcome={}; votes={}
    for i,a in enumerate(ARMS):
        log(f'HABITS {a} distinct={H[i,0]:.8f} 愛你={H[i,1]:.8f} marks={H[i,2]:.8f} closure={H[i,3]:.8f}')
        votes[a]=[]
        for j,(met,lim) in enumerate(zip(METRICS,BAR)):
            lo,hi=ci[:,i,j].tolist(); v=mean[i,j].item(); floor=-lim if j>=2 else -math.inf
            state='PASS' if lo>=floor and hi<=lim else 'FAIL' if hi<floor or lo>lim else 'UNRESOLVED'
            votes[a].append(state)
            fmt='+.8f' if j>=2 else '.8f'
            log(f'TEST {a} {met} {v:{fmt}} [{lo:{fmt}}, {hi:{fmt}}] margin={lim:.3f} {state}')
        outcome[a]='FAIL' if 'FAIL' in votes[a] else 'UNRESOLVED' if 'UNRESOLVED' in votes[a] else 'PASS'
        replay=int(h[a][:,5].eq(L).sum())
        pct=100*(1-A[i,1]/A[1,1]) if i else 0
        log(f'SUMMARY {a} payload={sizes.get(a,"reference")} TV={A[i,0]*100:.5f}% KL={A[i,1]:.8f} interval=[{ci[0,i,1]:.8f}, {ci[1,i,1]:.8f}] KL_reduction_vs_T8m={pct:+.4f}% replay={replay}/{N} ({100*replay/N:.3f}%) pass={votes[a].count("PASS")}/6 {outcome[a]}')
    def contrast(name,terms):
        coefs=t.tensor([terms.get(a,0.) for a in ARMS],dtype=D)
        v=(A[:,1]@coefs).item(); lo,hi=interval(a_boot[:,:,1]@coefs).tolist()
        log(f'PAIRED KL {name} {v:+.8f} [{lo:+.8f}, {hi:+.8f}]')
        return 'positive' if lo>0 else 'negative' if hi<0 else 'uncertain'
    pairs=[('I32','D32'),('O32','D32'),('Rest','D32'),('Sound32','Tag32'),('Sound32','Tag96'),('D32','G8m'),('Row','D32'),('Tag32','D32'),('Sound32','D32'),('T8m','D32'),('T8m','Tag32'),('T8m','Sound32'),('T8m','Split')]
    contrasts={(a,b):contrast(a+' minus '+b,{a:1,b:-1}) for a,b in pairs}
    contrast('interaction D32-Tag32-Sound32+T8m',{'D32':1,'Tag32':-1,'Sound32':-1,'T8m':1})
    anchors=votes['T8m']==['PASS','FAIL','PASS','PASS','PASS','PASS'] and outcome['G8m']=='PASS'
    decision='UNRESOLVED'
    if anchors:
        if sizes['D32']>=sizes['G8m'] or outcome['D32']=='FAIL': decision='REFUTED'
        elif outcome['D32']=='PASS': decision='SUPPORTED'
    log('D134 PRIMARY rescue',decision,'anchor pattern',anchors,'D32',outcome['D32'])
    log('SECONDARY equal-byte input and output both miss KL and lose to D32:',all(votes[a][1]=='FAIL' and contrasts[a,'D32']=='positive' for a in ['I32','O32']))
    log('SECONDARY Rest KL',votes['Rest'][1],'Sound32 minus Tag32',contrasts['Sound32','Tag32'],'Sound32 minus Tag96',contrasts['Sound32','Tag96'],'Row',outcome['Row'],'Split',outcome['Split'])
    passes=sorted((sizes[a],a) for a in sizes if outcome[a]=='PASS')
    log('PASSING payloads (bytes; tested only)',passes)
    if passes:
        size,arm=passes[0]
        log(f'LOWEST passing {arm} bytes={size} saved_vs_G8m={sizes["G8m"]-size} extra_vs_T8m={size-sizes["T8m"]}')

@t.inference_mode()
def main():
    stage('D134 daughter-eim1 EIM-1 | mask-aware targeted scales; D86 verified original protocol')
    gate('PREREG.md sha256 start '+sha('PREREG.md'),sha('PREREG.md')==PPIN)
    gate('weight sha256 start '+sha(WT),sha(WT)==WPIN)
    for p in (Path('analyze.py'),Path(ROOT)/'daughter.py',Path(WDIR)/'config.json',HERE.parents[1]/'tools'/'common.py'):
        log(p.name,'sha256='+sha(p))
    try: stock=load(threads=1)
    except Exception as exc:
        log('blocked:',repr(exc)); raise
    cfg=json.loads((Path(WDIR)/'config.json').read_text(encoding='utf8'))
    gate(f'torch={t.__version__} cpu threads={t.get_num_threads()} nice={os.nice(0)}', t.get_num_threads()==1 and stock.embed.device.type=='cpu' and os.nice(0)>=15)
    gate('reader dimensions, starter and unknown verified',stock.id['~']==0 and stock.id['＊']==1 and len(stock.vocab)==V and tuple(stock.c[k] for k in ('width','heads','layers','period'))==(128,2,2,128))
    log('FORMAT int8 nearest even, absmax/127 (all-zero uses 1); float32 scales of 4 bytes. float64 stock; float32 decode and compute. Bias deduplicated. G8m D32 I32 O32 Rest Tag32 Sound32 block=32; Tag96 block=96; Row block=384; Split regions=2.')
    log(f'RUN stock + {len(ARMS)-1} formats; free n={N} fresh seeds {SEED}..{SEED+N-1} paired exponential races; prompt=~ T={TEMP} new={L} adjacent={L-1} mask id=1 after mixing; law n={M} seeds {SEED}..{SEED+M-1} stock prefixes={M*L}')
    log(f'GATES TV <=0.010 (1%) KL <=0.020 nats/poem; distinct ±0.015 愛你 ±0.10 marks ±0.20 closure ±0.015; paired whole poems pointwise 95% percentile bootstrap {REPS} draws A={SA} B={SB}')
    planning()
    models,sizes=build(stock,cfg)
    stage('free writing and direct stock-page scoring')
    pages,stats=sample(models)
    h=habits(pages,stock.id)
    receipt(stats,h)
    stage('paired whole-poem intervals')
    report(stats,h,sizes)
    ritual=stock.generate('~',L,temperature=TEMP,seed=20261227)
    Path('poem.txt').write_text(ritual,encoding='utf8')
    log('RITUAL stock seed=20261227 poem.txt sha256='+sha('poem.txt'),repr(ritual))
    fresh=load(threads=1)
    gate('stock tensors and embeddings identical to fresh load',all(t.equal(stock.W[k],v) for k,v in fresh.W.items()) and t.equal(stock.embed,fresh.embed) and t.equal(stock.unembed,fresh.unembed))
    gate('weight sha256 end '+sha(WT),sha(WT)==WPIN)
    gate('PREREG.md sha256 end '+sha('PREREG.md'),sha('PREREG.md')==PPIN)
    stage('D134 complete; integrity gates passed')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as OUT:
        try: main()
        except Exception:
            traceback.print_exc(file=OUT)
            log('interrupted, original weight sha256',sha(WT))
            raise
