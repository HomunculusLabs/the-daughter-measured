"""D141. Run in this folder: dispatcher/dpy analyze.py
Single-slot, no tensor writes. Inputs: stock model, the two preregistered stock text archives.
"""
import sys
sys.dont_write_bytecode = True
import copy, csv, gzip, hashlib, itertools, json, math, os, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, load, poem, torch
from daughter import rms_norm

F = torch.float64
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
START = time.monotonic()
OUT = open('output.txt', 'w', encoding='utf8', buffering=1)
WEIGHT = Path(WDIR) / 'model.safetensors'
CFILE = HERE.parent / '20261225-burn-D91' / 'poems.jsonl.gz'
NFILE = HERE.parent / '20261225-wave7-D53' / 'poems.jsonl.gz'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CSHA = 'bac3d3b6e907ac813a3d3291fd44b9887891e960469cf10a0f261552edb1d7fe'
NSHA = 'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
CSTART, NSTART = 91000001, 53000001
SUFS = ('愛','也愛','疼')
LITS = '你我'
TEMP = 0.85
NB, NROT, NCTL, NN = 4000, 63, 64, 384
BITS = torch.tensor(list(itertools.product((0,1), repeat=3)),dtype=F)
LABELS = [''.join(map(str,row)) for row in BITS.long().tolist()]
SIG = BITS*2-1
LOW = torch.tensor([4,2,1])
HIGH = 7-LOW
FACTORS = 'TWR'

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def log(*a): print(*a,file=OUT)
def stamp(msg):
    t = f'{datetime.now().astimezone().isoformat(timespec="seconds")} elapsed={time.monotonic()-START:.1f}s cpu={time.process_time():.1f}s {msg}'
    log(t); print(t,flush=True)

def gate(ok,msg):
    log('GATE','PASS' if ok else 'FAIL',msg)
    if not ok: raise RuntimeError(msg)

def gen(seed): return torch.Generator().manual_seed(seed)
def s(x): return f'{float(x):+.5f}'
def vals(x): return ' '.join(s(v) for v in x)
def lengths(x): return x.norm(dim=-1,keepdim=True)
def quant(a,p): return float(torch.quantile(a,p))

def terms(z):
    """One paired 2^3 cube per leading index, TWR lexicographic, unscaled means in nats."""
    first = z[...,LOW]-z[...,0:1]
    last = z[...,7:8]-z[...,HIGH]
    asym = first-last
    a = asym[...,:2].mean(-1)
    j0 = z[...,6]-z[...,4]-z[...,2]+z[...,0]
    j1 = z[...,7]-z[...,5]-z[...,3]+z[...,1]
    tw = (j0+j1)/2
    tr = z @ (SIG[:,0]*SIG[:,2])/2
    wr = z @ (SIG[:,1]*SIG[:,2])/2
    intercept = z.mean(-1)
    gain = z @ SIG/4
    fitted = intercept[...,None] + gain @ (BITS-.5).T
    out = {'A':a, 'AT':asym[...,0], 'AW':asym[...,1], 'AR':asym[...,2],
           'JTW':tw,'JTR':tr,'JWR':wr,'K':j1-j0,'JTW0':j0,'JTW1':j1,'mu':intercept}
    for i,f in enumerate(FACTORS):
        out[f+'first'] = first[...,i]
        out[f+'last'] = last[...,i]
        out['gain'+f] = gain[...,i]
    return out,fitted

def test_terms():
    z = 1.1+SIG@torch.tensor([1.2,1.4,.3],dtype=F)
    z2 = z-.3*SIG[:,0]*SIG[:,1]
    z3 = z+.25*SIG.prod(1)
    t,fit = terms(torch.stack((z,z2,z3)))
    err = max(float((z-fit).abs().max()),float((t['A']-torch.tensor([0.,1.2,0.],dtype=F)).abs().max()),
              float((t['K']-torch.tensor([0.,0.,2.],dtype=F)).abs().max()),abs(float(t['JTW'][1])+1.2))
    gate(err<1e-12,f'algebra, not model data: additive / TW / pure triple A={vals(t["A"])} K={vals(t["K"])} err={err:.3g}')
    log('Additive test cube alone: log A',s(t['A'][0]),'pair probability-difference A at temp',TEMP,s(terms((z/(2*TEMP)).tanh())[0]['A']))

def geometry():
    d = W['descriptors'][:,ids2]
    dr = d.clone(); dr[2:4] = 0
    comp = torch.stack(((W['input.meaning'][:,2:4]@d[2:4]).T, W['input.word'][:,ids2].T,
                        (W['input.meaning']@dr).T))
    center = comp.mean(1)
    delta = comp[:,1]-comp[:,0]
    log('IDS 你 我:',ids2,'rows 2/3:',d[2:4].tolist(),'differing descriptor rows:',torch.where(d[:,0]!=d[:,1])[0].tolist())
    log('Fixed output bias(你)-bias(我):',s(W['bias'][0,Y]-W['bias'][0,I]),'max row drift',float((W['bias']-W['bias'][0]).abs().max()))
    for j,f in enumerate(FACTORS):
        log(f'{f} component norms 你,我={vals(lengths(comp[j]).flatten())} displacement={delta[j].norm():.5f}')
    def sum_cells(cp):
        return cp[:,0].sum(0)+BITS@(cp[:,1]-cp[:,0])
    real = sum_cells(comp)
    equal = sum_cells(comp/lengths(comp)*lengths(comp).mean(1,keepdim=True))
    err = float((real[[0,-1]]-E[ids2]).abs().max())
    gate(err<1e-12, f'000 and 111 stock input reconstruction max error {err:.3g}')
    log('TWR bit order 0=你 1=我',*LABELS)
    log('Cell norms:',vals(real.norm(dim=-1)),'equalized component control:',vals(equal.norm(dim=-1)))
    # Rotate only in the common orthogonal complement of all three midpoints.
    # The original triangular factor fixes every inner product of the three residual contrasts.
    q0,_ = torch.linalg.qr(center.T,mode='reduced')
    along = (delta@q0)@q0.T
    _,r = torch.linalg.qr((delta-along).T,mode='reduced')
    zr = torch.randn((NROT,E.shape[1],3),dtype=F,generator=gen(141001))
    zr = zr - q0 @ (q0.T @ zr)
    q,rq = torch.linalg.qr(zr,mode='reduced')
    q = q*torch.sign(torch.diagonal(rq,dim1=-2,dim2=-1)).unsqueeze(-2)
    rotated = along + (q@r).transpose(-1,-2)
    controls = torch.stack((center-.5*rotated,center+.5*rotated),dim=2)
    bank = torch.stack([sum_cells(c) for c in controls])
    err = max(float((lengths(bank)-lengths(real)).abs().max()),float((lengths(controls)-lengths(comp)).abs().max()),
              float((lengths(rotated)-lengths(delta)).abs().max()),float((torch.cdist(bank,bank)-torch.cdist(real,real)).abs().max()),
              float((controls.mean(2)-center).abs().max()))
    gate(err<1e-12, f'{NROT} joint rotations seed 141001 component, displacement, total norm, midpoint and distance max error {err:.3g}')
    log('RMS diagnostic divisor held at mean of the 8 per-cell subject divisors for first attention only:',float((real.square().mean(-1)+1e-6).sqrt().mean()))
    return real,equal,bank

def backgrounds():
    cs=[]; sample=[]
    with gzip.open(CFILE,'rt',encoding='utf8') as f:
        for line in f:
            typ,seed,txt = json.loads(line)
            if typ!='stock': continue
            assert seed==CSTART+len(cs) and len(txt)==81 and txt.startswith('~')
            cs.append((seed,txt[:25]+'~'))
            if len(cs) in (1,256): sample.append((seed,txt))
            if len(cs)==256: break
    assert len(cs)==256
    log(f'C D91 archive 256 stock seeds {cs[0][0]}..{cs[-1][0]}: ~ + 24 draws + ~ then subject and suffix')
    excluded = {p for _,p in cs}
    panels = {a+b:[] for a in LITS for b in SUFS}
    skip = {k:0 for k in panels}
    with gzip.open(NFILE,'rt',encoding='utf8') as f:
        for row,line in enumerate(f):
            txt=json.loads(line)
            assert len(txt)==81 and txt[0]=='~'
            if row in (0,145000,289999): sample.append((NSTART+row,txt))
            for key,lst in panels.items():
                if len(lst)>=NN: continue
                # Last token excluded so actual next draw exists; never filter by it.
                i=txt.find(key,1,len(txt)-1)
                while i!=-1:
                    if txt[:i] not in excluded:
                        lst.append((NSTART+row,txt[:i])); break
                    skip[key]+=1
                    i=txt.find(key,i+1,len(txt)-1)
    gate(row+1==290000,f'D53 N stock seeds {NSTART}..{NSTART+row} ({row+1} poems), ~ plus 80 draws, temperature 0.85')
    hits=sum(poem(m,seed)==txt for seed,txt in sample)
    gate(hits==len(sample),f'archives vs stock generate {hits}/{len(sample)} exactly at seeds {[x[0] for x in sample]}')
    for k,pages in panels.items():
        unique=len({bg for seed,bg in pages})
        gate(len({sd for sd,bg in pages})==len(pages) and all(set(bg+k)<=voc and bg not in excluded for sd,bg in pages),
             f'N {k} n={len(pages)} distinct={unique}, C exact history overlaps skipped during selection={skip[k]}, final seed={pages[-1][0] if pages else "NA"}')
    log('N first eligible occurrence per poem per stratum, no more than',NN,'per stratum. Distinct = exact pre-subject strings. Panels not independent.')
    return cs,panels

class Prefix:
    """Cache unedited histories once. Within a batch right padding has no attention mass.
    Tail keys shift half a key even across a ragged history/tail join. ID unchanged.
    """
    def __init__(self,pages,phrase):
        b = self.b = len(pages)
        rows = [m.encode(t) for seed,t in pages]
        tail = m.encode(phrase)
        assert 1 not in tail and all(1 not in row for row in rows)
        lens = torch.tensor([len(row) for row in rows])
        p = self.p = int(lens.max())
        k = self.k = len(tail)
        ii = torch.arange(b)
        ids = torch.tensor([r+[0]*(p-len(r)) for r in rows])
        self.tail = torch.tensor(tail)
        self.ids = torch.cat((ids,self.tail.expand(b,-1)),1)
        self.pos = lens[:,None]+torch.arange(k)
        self.past={}; self.priors=[]
        past_index = torch.arange(p)[None,:].expand(b,-1)
        allpos=torch.cat((past_index,self.pos),dim=1)
        valid=torch.cat((past_index<lens[:,None],torch.ones((b,k),dtype=torch.bool)),dim=1)
        mask = valid[:,None,:] & (self.pos[:,:,None]>=allpos[:,None,:])
        for idx in range(3):
            prior = W[f'position.{idx}'][self.pos[:,:,None],allpos[:,None,:]]
            self.priors.append(prior.masked_fill(~mask,-torch.inf)[:,None])
        def remember(h,name):
            raw=h@WT[name+'.k']
            delayed=torch.cat((torch.zeros((b,1,HALF),dtype=F),raw[:,:-1,:HALF]),dim=1)
            keys=torch.cat((delayed,raw[:,:,HALF:]),dim=-1)
            vv=h@WT[name+'.v'] if name!='pointer' else None
            self.past[name]=(keys.transpose(1,2).contiguous(),raw[ii,lens-1,:HALF].contiguous(),vv)
            return vv
        x=E[ids]
        for l,names in enumerate(HEADS):
            h=rms_norm(x); add=0
            for idx,name in enumerate(names):
                vv=remember(h,name)
                a=m._scores(h,name,idx).softmax(-1)
                add=add+(a@vv)@WT[name+'.o']
            x=x+add
            x=x+(rms_norm(x)@WT[f'layers.{l}.first']).relu()@WT[f'layers.{l}.second']
        remember(rms_norm(x),'pointer')

    def attention(self,h,name,idx):
        # h shape batch x interventions x suffix (including subject) x width.
        b,r,k,d=h.shape
        kt,last,vv=self.past[name]
        q=h@WT[name+'.q']; raw=h@WT[name+'.k']
        left=torch.cat((last[:,None,None,:].expand(b,r,1,-1),raw[:,:,:-1,:HALF]),dim=2)
        local=torch.cat((left,raw[:,:,:,HALF:]),dim=-1)
        past=(q.reshape(b,r*k,d)@kt).reshape(b,r,k,self.p)
        now=q@local.transpose(-1,-2)
        score=torch.cat((past,now),dim=-1)/math.sqrt(d)+self.priors[idx]
        if name=='pointer': return score[:,:,-1]
        a=score.softmax(-1)
        prev=(a[:,:,:,:self.p].reshape(b,r*k,self.p)@vv).reshape(b,r,k,d)
        return (prev + a[:,:,:,self.p:]@(h@WT[name+'.v'])) @ WT[name+'.o']

    def run(self,cells,hold=False,full=False):
        b,r=self.b,len(cells)
        x=E[self.tail].expand(b,r,-1,-1).clone()
        x[:,:,0]=cells[None]
        for l,names in enumerate(HEADS):
            h=rms_norm(x)
            if l==0 and hold:
                h[:,:,0]=x[:,:,0]/((REAL.square().mean(-1)+1e-6).sqrt().mean())
            add=0
            for idx,name in enumerate(names): add=add+self.attention(h,name,idx)
            x=x+add
            x=x+(rms_norm(x)@WT[f'layers.{l}.first']).relu()@WT[f'layers.{l}.second']
        h=rms_norm(x)
        ptr=self.attention(h,'pointer',2)
        logits=h[:,:,-1]@m.unembed.T+W['bias'][self.pos[:,-1]][:,None]
        both=torch.cat((logits,ptr),-1).softmax(-1)
        stock=both[:,:,:V].scatter_add(-1,self.ids[:,None,:].expand(-1,r,-1),both[:,:,V:])
        if full: return torch.stack((logits.softmax(-1),stock),dim=2)
        raw=torch.stack((logits,stock.log()),dim=2)
        lr=raw[...,Y]-raw[...,I]
        raw[...,1]=-torch.inf
        probs=(raw/TEMP).softmax(-1)[...,ids2]
        # b x mode(off/on) x cell x [raw L, sample P你, sample P我]
        return torch.cat((lr[...,None],probs),dim=-1).transpose(1,2).contiguous()

class Positional:
    # Stock forward calls embed[ids]. Supply exactly one patch per sequence, no other table changes.
    def __init__(self,site): self.site=site
    def __getitem__(self,ids):
        out=E[ids]; out[:,self.site]=REAL
        return out

def compare_forward(cs,panels):
    worst=[0.,0.]; cut=[0.,0.]; n=0
    for suf in SUFS:
        for lit in LITS:
            key=lit+suf
            nset=panels[key]
            pg=cs[:1]+(sorted(nset,key=lambda a:len(a[1]))[:1]+sorted(nset,key=lambda a:len(a[1]))[-1:] if nset else [])
            cached=Prefix(pg,key).run(REAL,full=True)
            for row,(_,bg) in enumerate(pg):
                ids=torch.tensor([m.encode(bg+key)])
                for on in (0,1):
                    tmp=copy.copy(m)
                    if not on:
                        tmp._scores=lambda x,name,i: (torch.full_like(m._scores(x,name,i),-torch.inf) if name=='pointer' else m._scores(x,name,i))
                    expected=tmp.forward(ids)[0,-1].exp()
                    err=float((expected-cached[row,0 if lit=='你' else 7,on]).abs().max())
                    worst[on]=max(worst[on],err)
                    tmp.embed=Positional(len(bg))
                    full=tmp.forward(ids.expand(8,-1))[:,-1].exp()
                    cut[on]=max(cut[on],float((full-cached[row,:,on]).abs().max()))
                n+=1
    gate(max(worst+cut)<1e-10, f'{n} constructed/ragged histories, stock forward vs cache off/on max errors={worst} all 8 hybrid full positions vs cache={cut}')

def real_panel(pages,key):
    parts=[]; matched=[]; held=[]
    for i in range(0,len(pages),32):
        batch=Prefix(pages[i:i+32],key)
        allcells=batch.run(torch.cat((REAL,EQUAL)))
        parts.append(allcells[:,:,:8]); matched.append(allcells[:,:,8:]); held.append(batch.run(REAL,hold=True))
    return torch.cat(parts),torch.cat(matched),torch.cat(held)

def anchor(cases):
    obs=[]
    for lit,indices in [('我',[7,3,5]),('你',[0,4,2])]:
        z=cases['C'+lit+'愛'][0][:,1]
        d=(z[:,:,1]-z[:,:,2]).mean(0)
        log(f'D91 {lit}愛 literal stock, T swap, W swap: mean D',vals(d[indices]))
        obs.extend(s(x) for x in d[indices])
    gate(obs==['+0.89264','+0.72019','+0.69458','-0.58068','+0.56523','+0.58852'], 'D91 anchor 6/6 mean probability differences at 0.85')

def control_panel(pages,key,first):
    # No changes to the history in controls. Vectorization keeps distinct key/value banks per prefix.
    h=pages[:NCTL]; parts=[]; err=0.
    for j in range(0,len(h),16):
        chunk=h[j:j+16]; cache=Prefix(chunk,key)
        check=cache.run(REAL)
        err=max(err,float((check-first[j:j+len(chunk)]).abs().max()))
        samples=[]
        for bank in ROT.split(4):
            z=cache.run(bank.flatten(0,1))[...,0].reshape(len(chunk),2,len(bank),8)
            samples.append(z)
        parts.append(torch.cat(samples,dim=2))
    z=torch.cat(parts)
    gate(err<1e-10 and bool(torch.isfinite(z).all()), f'{key} same contexts for real and all rotations, rebatched max error={err:.3g}')
    return z

def boot_stats(stats,n,seed):
    names=list(stats)
    x=torch.stack(list(stats.values()),dim=1)
    ids=torch.randint(n,(NB,n),generator=gen(seed))
    counts=torch.zeros(NB,n,dtype=F).scatter_add_(1,ids,torch.ones_like(ids,dtype=F))
    qs=torch.quantile((counts@x)/n,torch.tensor([.025,.975],dtype=F),dim=0)
    return {k:(float(mean),float(lo),float(hi)) for k,mean,lo,hi in zip(names,x.mean(0),qs[0],qs[1])}

def show_ci(t): return f'{s(t[0])} [{s(t[1])}, {s(t[2])}]'

def add_outputs(z):
    l,py,pi=z.unbind(-1)
    info,fit=terms(l)
    mass=py+pi
    d=py-pi
    du=(l/(2*TEMP)).tanh()
    ufit=(fit/(2*TEMP)).tanh()
    zero=((fit-info['mu'][:,None])/(2*TEMP)).tanh()
    dfit=mass*ufit
    assert float((d-du*mass).abs().max())<1e-12
    # Dropping the even terms alone: complement-odd part plus the intercept; keeps any 3-way term.
    dodd=mass*((info['mu'][:,None]+(l-l.flip(-1))/2)/(2*TEMP)).tanh()
    return info,fit,{'D':d,'Dadd':dfit,'Dodd':dodd,'pair':du,'pairAdd':ufit,'pairNoMu':zero}

def print_panel(tag,mode,pages,results,zrot,seed):
    lit=tag[1]; n=len(pages); h=min(NCTL,n)
    label=tag+' '+('on' if mode else 'off')
    log('\nPANEL',label,'n',n,'bootstrap seed',seed,'DESCRIPTIVE n<64' if n<NCTL else '')
    z,eq,hd=[r[:,mode] for r in results]
    l,py,pi=z.unbind(-1)
    stats,fit,trans=add_outputs(z)
    d,dfit=trans['D'],trans['Dadd']
    discrepancy=torch.stack((stats['AT']+stats['JTW']+stats['JTR'],stats['AW']+stats['JTW']+stats['JWR'],stats['AR']+stats['JTR']+stats['JWR']))
    assert float(discrepancy.abs().max())<1e-10
    assert all(bool(torch.isfinite(x).all()) for x in results)
    rms=float((l-fit).square().mean().sqrt())
    ci=boot_stats(stats,n,seed)
    for items in [('A','AT','AW','AR'),('Tfirst','Tlast','Wfirst','Wlast','Rfirst','Rlast'),('JTW','JTR','JWR','K','JTW0','JTW1'),('mu','gainT','gainW','gainR')]:
        log(label,' '.join(k+'='+show_ci(ci[k]) for k in items))
    ids=[]; seen=set()
    for j,(_,p) in enumerate(pages):
        if p not in seen: ids.append(j); seen.add(p)
    eqA=terms(eq[...,0])[0]['A']; hdA=terms(hd[...,0])[0]['A']
    log(label,f'RMS(L-Ladd)={rms:.5f} RMS(D-Dadd)={float((d-dfit).square().mean().sqrt()):.5f} A>0 pages={int((stats["A"]>0).sum())}/{n} SD(A)={float(stats["A"].std()):.5f} distinct={len(ids)} distinctA={s(stats["A"][ids].mean())} equalizedA={s(eqA.mean())} heldRMS_A={s(hdA.mean())}')
    log(label,'probability-scale asymmetry', ' '.join(k+'='+s(terms(v)[0]['A'].mean()) for k,v in trans.items()))
    log('CELL',label,'TWR meanL Ladd P你 P我 mass D Dadd Dodd pair pairAdd pairNoMu Pr(L>0)')
    cols=[l,fit,py,pi,py+pi,*trans.values(),(l>0).double()]
    avg=torch.stack(cols,dim=-1).mean(0)
    for j,code in enumerate(LABELS):
        log('CELL',label,code,vals(avg[j]))
    # Signs as in D91. Negative stock 你, positive stock 我; each single swap leaves (or makes) 你 leading.
    real_idx=[0,4,2] if lit=='你' else [7,3,5]
    target=torch.tensor([-1,1,1] if lit=='你' else [1,1,1],dtype=F)
    good={}
    for k,v in trans.items():
        a=v[:,real_idx]; yes=(a*target)>0
        good[k]=bool(((a.mean(0)*target)>0).all())
        log('CHOICE',label,k,'mean stock/Tswap/Wswap',vals(a.mean(0)),f'D91-signs={good[k]} all-three-pages={int(yes.all(1).sum())}/{n}', 'P(你|pair) means' if k.startswith('pair') else '',vals(((a+1)/2).mean(0)) if k.startswith('pair') else '')
    for which,j in zip('TWR',([4,2,1] if lit=='你' else [3,5,6])):
        base=d[:,real_idx[0]]; patch=d[:,j]
        log('SWAP',label,which, 'meanD',s(base.mean()),'to',s(patch.mean()),'changed winner',f'{int((base*patch<0).sum())}/{n}', 'mean raw signed gain',s(stats[which+('first' if lit=='你' else 'last')].mean()))
    # Save output by page, including repeated texts. No order or response information from later draws.
    for i,(sd,bg) in enumerate(pages):
        for code,line in zip(LABELS,torch.stack((l[i],py[i],pi[i],fit[i],eq[i,:,0],hd[i,:,0]),dim=1).tolist()):
            cells_writer.writerow([tag,mode,sd,len(bg),hashlib.sha256(bg.encode()).hexdigest()[:16],code,*line])
    # Observed and null compared over exactly the same rows, never full sample vs limited rows.
    short={k:float(v[:h].mean()) for k,v in stats.items()}
    nulls={k:v.mean(0) for k,v in terms(zrot[:,mode])[0].items()}
    tails={}
    for k in ('A','AT','AW','Tfirst','Tlast','Wfirst','Wlast','Rfirst','Rlast','JTW'):
        a=nulls[k].abs(); b=short[k]
        ge=int((a>=abs(b)).sum()); tails[k]=(1+ge)/(NROT+1)
        log('ROT',label,k,f'n={h} actual={s(b)} |null| median={quant(a,.5):.5f} p95={quant(a,.95):.5f} max={float(a.max()):.5f} ge={ge}/{NROT} tail={tails[k]:.6f}')
    for j in range(-1,NROT):
        ctl_writer.writerow([tag,mode,h,j,*[short[k] if j==-1 else float(nulls[k][j]) for k in stats]])
    return {'ci':ci,'rms':rms,'subA':short['A'],'tail':tails['A'],'n':n,'good':good,'hdA':float(hdA.mean()),'eqA':float(eqA.mean()),'dA':float(terms(d)[0]['A'].mean()),'dAddA':float(terms(dfit)[0]['A'].mean())}

def cleared(row,sign):
    t=row['ci']
    return row['n']>=64 and ((t['A'][1]>.25) if sign>0 else (t['A'][2]<-.25)) and all(t[k][0]*sign>0 for k in ('AT','AW')) and row['tail']<=.05 and row['subA']*sign>0

def adequate(row):
    return row['n']>=64 and row['rms']<.10 and all(lo>-.25 and hi<.25 for k,(mu,lo,hi) in row['ci'].items() if k in ('A','AT','AW','AR','JTW','JTR','JWR','K'))

def beyond(row,k):
    lo,hi=row['ci'][k][1:]; return row['n']>=64 and (lo>.25 or hi<-.25)

def verdict(summary):
    log('\nSUMMARY: pointwise paired 95% percentile intervals. Positive = first gain > last loss; nats before temperature. Starred test set = C (either ID; identical off), N你, N我, 愛 off ONLY.')
    for mode in (0,1):
        for suf in SUFS:
            for group in ('C','N'):
                keys=[group+lit+suf for lit in LITS]
                if not all((tag,mode) in summary for tag in keys): continue
                rows=[summary[tag,mode] for tag in keys]
                mname='on' if mode else 'off'
                for tag,t in zip(keys,rows):
                    a=t['ci']
                    log('SUMMARY',tag,mname,'n='+str(t['n']),'A='+show_ci(a['A']),f'AT={s(a["AT"][0])} AW={s(a["AW"][0])} JTW={s(a["JTW"][0])} JTR={s(a["JTR"][0])} JWR={s(a["JWR"][0])} K={s(a["K"][0])} RMSE={t["rms"]:.5f} tail={t["tail"]:.6f} equal={s(t["eqA"])} fixed={s(t["hdA"])} D_A={s(t["dA"])} Dadd_A={s(t["dAddA"])} clear+={cleared(t,1)} clear-={cleared(t,-1)}')
                log('D91 all stock and single-cue mean preference signs',group,suf,mname,' '.join(k+'='+str(all(t['good'][k] for t in rows)) for k in rows[0]['good']))
    study=[summary[tag,0] for tag in ('C你愛','N你愛','N我愛') if (tag,0) in summary]
    out='UNRESOLVED'
    if len(study)==3:
        if all(cleared(t,1) for t in study): out='SUPPORTED'
        elif all(cleared(t,-1) for t in study): out='REVERSED'
        elif all(adequate(t) for t in study): out='REFUTED'
        elif any(beyond(t,'A') for t in study) or any(all(beyond(t,k) for t in study) for k in ('JTW','JTR','JWR','K')): out='PARTIAL'
    log('PRIMARY A floor +/-0.25 nat; matched tails <=0.05; both component signs; minimum n=64. Calls C, N你, N我: positive', [cleared(t,1) for t in study], 'negative',[cleared(t,-1) for t in study], 'equivalent',[adequate(t) for t in study])
    return out

if __name__=='__main__':
    stamp('D141 | EIM-1 | 20261227-burn-D141 | D91 subject-only factorial')
    lock=sha('PREREG.md'); log('PREREG.md sha256 before',lock,'analyze.py sha256',sha('analyze.py'))
    for name,path,target in (('start weights',WEIGHT,SHA),('D91',CFILE,CSHA),('D53',NFILE,NSHA)):
        h=sha(path); gate(h==target,name+' sha256 '+h)
    test_terms()
    m=load(threads=1)
    W,E=m.W,m.embed; WT={n:w.T.contiguous() for n,w in W.items()}
    voc=set(m.vocab)-{'＊'}; ids2=m.encode(LITS); Y,I=ids2
    V,DIM=E.shape; HALF=DIM//2
    HEADS=[[f'layers.{l}.heads.{i}' for i in range(2)] for l in range(2)]
    gate(E.device.type=='cpu' and E.dtype==F and torch.get_num_threads()==1 and (V,DIM)==(384,128) and set(LITS+''.join(SUFS))<=voc,
         f'CPU torch {torch.__version__} {E.dtype} threads={torch.get_num_threads()} nice={os.nice(0)} vocab={V} width={DIM}')
    REAL,EQUAL,ROT=geometry()
    cs,panels=backgrounds()
    compare_forward(cs,panels)
    cases={}; histories={}
    for group in ('C','N'):
        for suf in SUFS:
            for lit in LITS:
                key=lit+suf; tag=group+key
                hist=cs if group=='C' else panels[key]
                if not hist:
                    log(tag,'empty; not tested'); continue
                histories[tag]=hist
                cases[tag]=real_panel(hist,key)
            if group=='C':
                err=max(float((x[:,0]-y[:,0]).abs().max()) for x,y in zip(cases['C你'+suf],cases['C我'+suf]))
                gate(err<1e-12,f'ID invariance off, C {suf} max err {err:.3g}')
                if suf=='愛': anchor(cases)
    stamp('real panels and anchor ready')
    log('L raw log odds 你 vs 我; on = stock score/ID mixing, off = vocabulary; no temperature or mask for L.')
    log('P你 P我 are masked id 1, temp 0.85. D=P你-P我; Dadd=observed mass times additive tanh; Dodd=keep intercept plus odd terms only. pair = D/mass, pairAdd additive, pairNoMu additive without intercept. CHOICE converts to P(你|pair) for last three.')
    log('Tfirst=L100-L000, Tlast=L111-L011 etc.; AT=Tfirst-Tlast, A=(AT+AW)/2. J = conditional cross differences averaged over third; K=JTW1-JTW0. 4000 paired draws per pointwise 95% interval.')
    log('ROT ge relative to absolute effect; tail=(1+ge)/64. Null rows: 0..62; actual=-1. ID shared for each rotation across panels.')
    results={}
    with gzip.open('cells.tsv.gz','wt',encoding='utf8') as fo, open('controls.tsv','w',encoding='utf8') as fc:
        cells_writer=csv.writer(fo,delimiter='\t',lineterminator='\n')
        cells_writer.writerow(['panel','on','seed','bg_len','bg_sha16','TWR','L','P你','P我','Ladd','Lequal','LfixedRMS'])
        ctl_writer=csv.writer(fc,delimiter='\t',lineterminator='\n')
        ctl_writer.writerow(['panel','on','n','rot',*terms(BITS[:,0])[0]])
        for j,(tag,pages) in enumerate(histories.items()):
            controls=control_panel(pages,tag[1:],cases[tag][0])
            # Same bootstrap indices on constructed backgrounds across IDs and suffixes; on/off paired.
            seed=141100 if tag[0]=='C' else 141100+j
            for mode in (0,1):
                results[tag,mode]=print_panel(tag,mode,pages,cases[tag],controls,seed)
            stamp(tag+' controls + bootstrap complete')
    decision=verdict(results)
    ritual=poem(m,20261227)
    Path('poem.txt').write_text(ritual,encoding='utf8')
    log('Stock ritual excluded seed 20261227',json.dumps(ritual,ensure_ascii=False))
    gate(torch.equal(E,(W['input.word']+W['input.meaning']@W['descriptors']).T) and torch.equal(m.unembed,(W['output.word']+W['output.meaning']@W['descriptors']).T),'model embedding and readout intact')
    gate(sha('PREREG.md')==lock,'PREREG.md unchanged '+lock)
    end=sha(WEIGHT); gate(end==SHA,'end weights sha256 unchanged '+end)
    log('VERDICT D141',decision,'primary asymmetric-interaction test, 愛 vocabulary log odds')
    stamp('complete')
    OUT.close()
