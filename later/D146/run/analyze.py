"""D146. From this directory: dispatcher/dpy analyze.py
Run without arguments. CPU only. No training, no serialized parameters. See PREREG.md.
"""
import sys
sys.dont_write_bytecode = True
import csv, copy, gzip, hashlib, math, os, time, traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, Daughter
from daughter import rms_norm
WFILE = Path(WDIR)/'model.safetensors'
EXPECT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN = 'f3758107ab2d2f563b2a28d52f5a1905ef05f7e36438e94052d88c8f44af5138'
FIRST, N, L, BATCH = 146827001, 1536, 80, 64
NSIM, TOL = 5000, 1e-9
FIVE = '~。\n？！'
SEVEN = FIVE+'， '
SIDES, REPS, MODES = ('input','output'), 'RNP', ('full','global','column')
DT = torch.float64
START = time.monotonic()
OUT = open('output.txt','w',encoding='utf8',buffering=1)

def log(*args):
    print(*args, file=OUT, flush=True)

def marker(*args):
    print(f'{time.monotonic()-START:.1f}s', *args,flush=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def display(s): return s.replace('\n','⏎').replace(' ','␣')
def peak(x): return float(x.abs().max())
def require(ok,msg):
    if not ok: raise AssertionError(msg)

def identical(a,b):
    return torch.equal(a.contiguous().view(torch.int64),b.contiguous().view(torch.int64))

def identity(phase):
    dig = [sha(f) for f in [WFILE,'PREREG.md','analyze.py']]
    log(phase,datetime.now().astimezone().isoformat(timespec='seconds'),'weights sha256',dig[0],'PREREG.md sha256',dig[1],'analyze.py sha256',dig[2])
    require(dig[:2]==[EXPECT,PLAN], 'identity gate')
    return dig

# Incremental generator adapted from runs/20261225-burn-D39-repl/analyze.py write_batch.
# Project the incoming character once per layer; put the delayed half of k in the NEXT cell.
def writer(m, first):
    b = BATCH; w = m.W; d = m.c['width']; half = d//2; v = m.c['vocab']
    gens = [torch.Generator().manual_seed(seed) for seed in range(first,first+b)]
    page = torch.full((b,L+1),m.id['~'],dtype=torch.long)
    layers = [[f'layers.{l}.heads.{j}' for j in range(2)] for l in range(2)]
    names = sum(layers,[]) + ['pointer']
    weights = {s:torch.cat([w[s+'.'+k] for k in ('qk' if s=='pointer' else 'qkv')]) for s in names}
    K = {s:torch.zeros((b,L+1,d),dtype=DT) for s in names}
    V = {s:torch.empty((b,L,d),dtype=DT) for s in names[:-1]}
    def read(u,s,j,t):
        q,k,*vs = F.linear(u,weights[s]).split(d,1)
        bank = K[s]
        bank[:,t,half:] = k[:,half:]; bank[:,t+1,:half] = k[:,:half]
        a = (bank[:,:t+1] @ q.unsqueeze(2)).squeeze(2)/math.sqrt(d) + w[f'position.{j}'][t,:t+1]
        if s=='pointer': return a
        V[s][:,t] = vs[0]
        z = (a.softmax(1).unsqueeze(1) @ V[s][:,:t+1]).squeeze(1)
        return F.linear(z,w[s+'.o'])
    for t in range(L):
        x = m.embed[page[:,t]]
        for l,names_l in enumerate(layers):
            u = rms_norm(x)
            x = x + sum(read(u,s,j,t) for j,s in enumerate(names_l))
            x = x + F.linear(F.linear(rms_norm(x),w[f'layers.{l}.first']).relu(),w[f'layers.{l}.second'])
        u = rms_norm(x)
        mix = torch.cat((u@m.unembed.T+w['bias'][t],read(u,'pointer',2,t)),1).softmax(1)
        p = mix[:,:v].contiguous(); p.scatter_add_(1,page[:,:t+1],mix[:,v:]); p[:,1]=0
        prob = (p.log()/0.85).softmax(1)
        page[:,t+1] = torch.cat([torch.multinomial(r,1,generator=g) for r,g in zip(prob.unbind(),gens)])
    return page

def corpus(m):
    require(N%BATCH==0,'batching')
    a = torch.cat([writer(m,FIRST+k) for k in range(0,N,BATCH)])
    require(a.shape==(N,L+1) and (a[:,0]==m.id['~']).all() and not (a==1).any(),'page shape or mask')
    for i in [0,1,N-2,N-1]:
        require(m.generate('~',L,temperature=.85,seed=FIRST+i)==m.decode(a[i].tolist()),'stock-generated text mismatch')
    prefix = a[:1,:-1]
    growing = torch.stack([m.forward(prefix[:,:j+1])[0,-1] for j in range(L)])
    err = peak(m.forward(prefix)[0]-growing)
    require(err<TOL,'growing window')
    lines = [m.decode(row) for row in a.tolist()]
    blob = ''.join(display(line)+'\n' for line in lines).encode()
    Path('poems.txt.gz').write_bytes(gzip.compress(blob,mtime=0))
    require([m.encode(s.replace('⏎','\n').replace('␣',' ')) for s in blob.decode().splitlines()]==a.tolist(),'serialization')
    log(f'fresh stock: {N} poems x {L} draws = {N*L} targets; seeds {FIRST}..{FIRST+N-1}, prompt ~, T=0.85 ＊ blocked. raw stock scoring T=1, ＊ included, copy on')
    log(f'fast writer vs stock generate: first and last two seeds 4/4 exact; growing-page check max abs log error {err:.3g}; corpus UTF8 ⏎=newline ␣=space sha256 {hashlib.sha256(blob).hexdigest()}')
    return a

# Model.forward reads only these two effective tables and the unchanged remainder.
# Share W read-only; no effective edit touches W, bias, ids, scatter labels or generation.
def lookup(m,tables):
    cp = copy.copy(m)
    cp.embed,cp.unembed = [x.contiguous().T for x in tables]
    assert cp.W is m.W and cp.W['bias'] is m.W['bias']
    return cp

def two_sum(x,y):
    # Knuth TwoSum: exact x+y is the (rounded high, low) expansion.
    a = x+y
    z = a-x
    return a, (x-(a-z))+(y-z)

def signed_diffs(t,ii):
    x = t[:,ii]
    return x[:,:,None]-x[:,None,:]

def build(m,si):
    d = m.W['descriptors']; n,v = d.shape
    T = [m.embed.T,m.unembed.T]
    q,_ = torch.linalg.qr(d.T,mode='reduced'); P = q@q.T
    u,s,vh = torch.linalg.svd(d,full_matrices=False)
    require((s>s[0]*1e-12).all(),'D not full row rank')
    # Invertible row mixing (row addition with unipotent triangular matrix) and scaling.
    mix = torch.eye(n,dtype=DT) + torch.diag(torch.full((n-1,),.5,dtype=DT),diagonal=-1)
    alt = torch.linspace(.25,3,n,dtype=DT)[:,None]*(mix@d)
    qm = torch.linalg.qr(alt.T,mode='reduced').Q
    basis_err = max(peak(P-qm@qm.T),peak(P-vh.T@vh),peak(P@P-P))
    card_diff = peak(signed_diffs(d,si))
    same = torch.where((d==d[:,si[:1]]).all(0))[0].tolist()
    require(card_diff==0 and sorted(same)==sorted(si) and basis_err<TOL,'D, sign or basis gate')
    log(f'D shape {n} x {v}; rank {len(s)}, orthogonal complement dimension {v-len(s)}, min singular {s[-1]:.10f}, basis/Q/SVD/idempotence max error {basis_err:.3g}')
    log('exact identical descriptor group',display(m.decode(same)),'ids',same,'pair max',card_diff)
    gram = torch.eye(n,dtype=DT) + d@d.T
    part = {(r,c):[] for r in REPS for c in 'KS'}
    uncut = defaultdict(list); raw = defaultdict(list)
    energy0=energy1=0.
    for side,t in zip(SIDES,T):
        w,A = [m.W[side+'.'+k] for k in ['word','meaning']]
        star = torch.linalg.solve(gram,d@t.T).T.contiguous()
        shift = torch.linalg.solve(gram,(A-w@d.T).T).T.contiguous()
        # P has a linear meaning projection, shown here independently using the SVD.
        mp = (t@vh.T/s) @ u.T
        ks = {'R':A@d,'N':star@d,'P':t@P}
        raw['R'].append(w+A@d)
        raw['N'].append((w+shift@d)+(A-shift)@d)
        raw['P'].append(t@(torch.eye(v,dtype=DT)-P)+mp@d)
        err = max(peak(A-shift-star),peak(w+shift@d-(t-ks['N'])),peak((t-ks['N'])@d.T-star),peak(mp@d-ks['P']),peak((t-ks['P'])@d.T),peak((t-ks['P'])@P))
        initial = float(w.square().sum()+A.square().sum())
        minimized = float((t-ks['N']).square().sum()+star.square().sum())
        energy0+=initial; energy1+=minimized
        log(f'{side} minimum norm stationarity, independent joint shift and P linear/orthogonal max error {err:.3g}; joint norm² {initial:.7f}→{minimized:.7f} saved={(1-minimized/initial)*100:.6f}%')
        require(err<TOL and initial>=minimized,'N/P identity')
        for r,k in ks.items():
            if r=='R':
                z = w; lo = torch.zeros_like(w); merged = w+k
            else:
                z,lo = two_sum(t,-k)
                a,b = two_sum(z,k)
                merged = a + (b+lo)
            require(identical(merged,t),'exact total mismatch')
            pair_err = max(peak(signed_diffs(k,si)),peak(signed_diffs(z,si)-signed_diffs(t,si)))
            log(f'  {r} {side} ||K||F={k.norm():.8f} ||S||F={z.norm():.8f} K·S={float((k*z).sum()):.9f} K²/T²={float(k.square().sum()/t.square().sum()):.7f} pair_err={pair_err:.3g} S_low_max={peak(lo):.3g} bitwise_total={identical(merged,t)} ordinary_total_err={peak(raw[r][-1]-t):.3g}')
            require(pair_err<TOL and peak(raw[r][-1]-t)<TOL,'contrast or raw total gate')
            part[r,'K'].append(k); part[r,'S'].append(z)
            uncut[r].append(merged)
        for a in range(len(si)):
            for b in range(a):
                diff=t[:,si[a]]-t[:,si[b]]
                log(f'  pair {side} {display(FIVE[b]+FIVE[a])} norm={diff.norm():.8f}')
    log(f'N combined saved joint squared norm {(1-energy1/energy0)*100:.6f}%')
    return T,part,uncut,raw

def parity(m,pages,uncut,raw):
    # All stock, compensated and ordinary independent charts evaluated before ANY knockout.
    exact = {r:lookup(m,uncut[r]) for r in REPS}
    naive = {r:lookup(m,raw[r]) for r in REPS}
    count=defaultdict(int); delta=defaultdict(float); changed=defaultdict(int)
    for batch in pages.split(BATCH):
        x=batch[:,:-1]; ref=m.forward(x)
        for r in REPS:
            out=exact[r].forward(x)
            require(identical(ref,out),f'{r} does not have bitwise stock parity')
            count[r]+=out.numel()
            other=naive[r].forward(x)
            delta[r]=max(delta[r],peak(other-ref))
            changed[r]+=int((other.argmax(2)!=ref.argmax(2)).sum())
    for r in REPS:
        log(f'BEFORE ABLATION {r} bitwise exact stock log probabilities {count[r]}/{N*L*len(m.vocab)}, max |ΔlnP|=0; ordinary independent reconstruction max |ΔlnP|={delta[r]:.4g}, top changes={changed[r]}')
        require(count[r]==N*L*len(m.vocab) and delta[r]<TOL and changed[r]==0,'stock gate')
    log('STOCK GATES PASSED. Now forming edits. All effective edits share unchanged stock W including bias.')

def interventions(m,T,part,si):
    # Use common effective norms on each side, never a parameter-count or row-count proxy.
    glob=[min(a[j].norm() for a in part.values()) for j in range(2)]
    col=[torch.stack([a[j].norm(dim=0) for a in part.values()]).amin(0) for j in range(2)]
    for j,side in enumerate(SIDES):
        log(f'matched {side} global Frobenius={glob[j]:.8f}; per-column common Frobenius={col[j].norm():.8f}, min={col[j].min():.8f} max={col[j].max():.8f}')
    models={}; checks=[]
    for mode in MODES:
        for (r,c),a in part.items():
            tables=[]
            for j,h in enumerate(a):
                if mode=='full':
                    # Remainder S is the high (correctly rounded) term of T−K.
                    y=part[r,('S' if c=='K' else 'K')][j]
                    checks.append(peak(tables_delta(T[j],y)-h))
                else:
                    target=glob[j] if mode=='global' else col[j]
                    def norms(x): return x.norm() if mode=='global' else x.norm(dim=0)
                    scale=target/norms(h).clamp_min(1e-200)
                    require((scale<=1+1e-12).all(),'not removal')
                    y=T[j]-h*scale
                    checks.append(peak(norms(T[j]-y)-target))
                tables.append(y)
            models[mode+'.'+r+c]=lookup(m,tables)
    log(f'full and size-matched effective edit max dose error {max(checks):.3g}')
    require(max(checks)<TOL,'edit dose')
    # Actual native zero paths test R, without modifying the source tensors.
    for c,keys in [('K',['descriptors']),('S',['input.word','output.word'])]:
        w=dict(m.W)
        for k in keys: w[k]=torch.zeros_like(w[k])
        native=Daughter(w,{'config':m.c,'vocab':m.vocab})
        eff=models['full.R'+c]
        require(identical(eff.embed,native.embed) and identical(eff.unembed,native.unembed) and identical(eff.W['bias'],native.W['bias']),'native released cut tables')
        models['native.'+c]=native
    # Signs only. Algebraically equivalent centering in each chart, independently formed.
    centered=[]; diffs=[]
    for t in T:
        h=t.clone(); h[:,si]=t[:,si].mean(dim=1,keepdim=True)
        centered.append(h); diffs.append(t[:,si]-h[:,si])
    models['center.both']=lookup(m,centered)
    models['center.in']=lookup(m,[centered[0],T[1]])
    models['center.out']=lookup(m,[T[0],centered[1]])
    for r in REPS:
        alt=[]
        for j,t in enumerate(T):
            z=part[r,'S'][j]; h=t.clone()
            h[:,si]=z[:,si].mean(1,keepdim=True)+part[r,'K'][j][:,si]
            alt.append(h)
        err=max(peak(a-b) for a,b in zip(centered,alt))
        require(err<TOL,'centered effective tables')
        log(f'center {r} max table discrepancy {err:.3g}')
        models['center.'+r]=lookup(m,alt)
    rng = torch.Generator().manual_seed(146009)
    errs=[]
    for i in range(19):
        tables=[]
        for t,d in zip(T,diffs):
            k=d.size(0)
            delta=d[torch.randperm(k,generator=rng)]*(2*torch.randint(2,(k,1),generator=rng)-1)
            h=t.clone(); h[:,si]-=delta
            actual=(t-h)[:,si]
            errs.extend((peak(actual.sum(1)),peak(actual.T@actual-d.T@d),peak(actual.norm(dim=0)-d.norm(dim=0))))
            tables.append(h)
        models[f'sham.{i:02d}']=lookup(m,tables)
    require(max(errs)<TOL,'sham norm checks')
    log('center perturbation Frobenius in/out',*(f'{x.norm():.8f}' for x in diffs),f'19 signed shams: Gram/zero-sum/column error max {max(errs):.3g}')
    return models

def tables_delta(t,y): return t-y

# Expose pre-normalization pointer scores and final hidden states without editing bias.
# The common counterfactual cost is also checked using a second softmax on unbiased logits.
class PointReader(Daughter):
    def _scores(self,x,name,index):
        val=super()._scores(x,name,index)
        if name=='pointer': self.final=x; self.posscore=val
        return val

def stock_and_census(m,inputs):
    reader=PointReader(m.W,{'config':m.c,'vocab':m.vocab}); cache={}
    lp=reader.forward(inputs,cache)
    b,l,v=lp.shape
    index=inputs[:,None,:].expand(-1,l,-1)
    copied=torch.zeros_like(lp).scatter_add_(2,index,cache['copy'])
    adjusted = (lp.exp()-copied) * (-m.W['bias'][:l]).exp() + copied
    benchmark=(adjusted/adjusted.sum(-1,keepdim=True)).log()
    scores=torch.cat((reader.final @ m.unembed.T, reader.posscore),dim=2).softmax(-1)
    alt=scores[:,:,:v].clone().scatter_add_(2,index,scores[:,:,v:]).log()
    err=peak(alt-benchmark)
    require(err<TOL and identical(lp,m.forward(inputs)),'census penalty / stock reader')
    return lp,benchmark,err

def score(m,pages,models,si):
    # Only selected log probabilities retained, not logits or parameters.
    vals=defaultdict(list); errs=defaultdict(float)
    for k,batch in enumerate(pages.split(BATCH)):
        x=batch[:,:-1]; y=batch[:,1:]
        base,census,ce=stock_and_census(m,x)
        errs['census']=max(errs['census'],ce)
        writable=base.clone(); writable[:,:,1]=-torch.inf
        top=writable.argmax(-1)
        idx=torch.stack([y,top,y.roll(1,dims=0)],dim=2)
        vals['target'].append(idx)
        def sel(lp): return lp.gather(2,idx)
        selbase=sel(base)
        vals['census'].append(selbase-sel(census))
        mass=base[:,:,si].logsumexp(2)
        temp={}
        for key,arm in models.items():
            lp=arm.forward(x)
            require(torch.isfinite(lp).all(),key+' nonfinite')
            if key.startswith('native.'):
                require(identical(temp['full.R'+key[-1]],lp),'R vs native zero path')
                continue
            if key.startswith('center.') and key.split('.')[1] in REPS:
                errs[key]=max(errs[key],peak(lp-temp['center.both']))
                continue
            if key in ('full.RK','full.RS','center.both'): temp[key]=lp
            if key.startswith('center.'):
                total=selbase[:,:,0]-sel(lp)[:,:,0]
                anysign=mass-lp[:,:,si].logsumexp(2)
                vals[key].append(torch.stack([total,anysign,total-anysign],dim=2))
            elif key.startswith('sham.'):
                vals[key].append(selbase[:,:,0]-sel(lp)[:,:,0])
            else:
                vals[key].append(selbase-sel(lp))
        if (k+1)%4==0: marker('scored',BATCH*(k+1),'poems under all edits')
    for key,e in errs.items(): log(f'all raw log-probabilities {key} independent max error {e:.5g}')
    log('R full K and S cuts bitwise identical to native zero paths on all fresh prefixes')
    require(max(errs.values())<TOL,'centering/census check')
    return {k:torch.cat(v) for k,v in vals.items()}

# Whole-poem paired inference. Each elementary count or loss sum gets one row per poem.
# Store the ledger as sufficient statistics and apply the same draws to every ratio.
class Ledger:
    def __init__(self):
        self.data={}; self.rng=torch.Generator().manual_seed(146010)
    def put(self,key,cell):
        if cell.ndim==2: cell=cell.sum(1)
        require(cell.shape==(N,) and key not in self.data,'ledger '+key)
        self.data[key]=cell.double()
    def resample(self):
        cols=list(self.data)
        matrix=torch.stack(list(self.data.values()),dim=1)
        with open('poem_stats.tsv','w',encoding='utf8',newline='') as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['seed']+cols)
            for i,row in enumerate(matrix.tolist()):
                w.writerow([i+FIRST]+[int(x) if x==int(x) else x for x in row])
        counts=torch.zeros((NSIM,N),dtype=DT)
        for block in counts.split(250):
            ix=torch.randint(N,block.shape,generator=self.rng)
            block.scatter_add_(1,ix,torch.ones_like(block))
        sums=torch.cat([matrix.sum(0,keepdim=True),counts@matrix],0).T.contiguous()
        self.out=dict(zip(cols,sums.unbind()))
    def __getitem__(self,key): return self.out[key]
    def ratio(self,num,den): return self[num]/self[den]

# indexes: K=0 C=1 S=2 none=3 tie=4. In the two-way comparison C cannot win.
def winners(h,withc=True):
    if not withc:
        h=h.clone(); h[:,:,1]=-torch.inf
    val,who=h.max(2)
    runner=h.topk(2,dim=2).values[:,:,1]
    who[val-runner<=TOL]=4
    who[val<=0]=3
    return who

def mask_for(y,ii):
    return torch.isin(y,torch.tensor(ii,dtype=torch.long))

def tabulate(m,dat,si):
    y,top,bogus=dat['target'].unbind(2)
    signs=mask_for(y,si); seven=mask_for(y,m.encode(SEVEN))
    g={'all':torch.ones_like(y,dtype=torch.bool),'five':signs,'rest':~signs,'seven':seven,'words':~seven}
    g.update({display(ch):y==m.id[ch] for ch in SEVEN})
    prior=torch.cat([torch.full((N,1),m.id['~']),y[:,:-1]],dim=1)
    pos=torch.arange(L)[None,:]; dist=pos-((prior==m.id['~'])*pos).cummax(1).values+1
    pair=mask_for(y,m.encode('愛你'))
    g.update({'open':dist==1,'late':dist>=6,'love':pair,'nonlove':~pair})
    ledger=Ledger()
    for name,mask in g.items(): ledger.put('n.'+name,mask)
    classes={}; taglines=[]
    for mode in MODES:
        for r in REPS:
            tag=mode+'.'+r
            costs=torch.stack([dat[tag+'K'],dat['census'],dat[tag+'S']],dim=2)
            for which,idx,useC in [('draw',0,True),('two',0,False),('top',1,True),('mismatch',2,True)]:
                if mode!='full' and which in ('mismatch','top'): continue
                h=costs[:,:,:,idx]; labels=winners(h,useC)
                if which=='draw': classes[tag]=labels
                key=tag+'.'+which+'.'
                for val,k in enumerate('KCSOT'): ledger.put(key+k,labels==val)
                if which=='top': continue
                for val,k in enumerate('KCS'):
                    if (not useC) and k=='C': continue
                    ledger.put(key+'cost'+k,h[:,:,val])
                for k,mask in g.items():
                    if k=='all': continue
                    if which!='draw' and k not in ['five','rest','~','⏎']: continue
                    if which=='mismatch':
                        # The rotation is within generation/scoring batch, so apply it to the mask too.
                        mask=mask.view(-1,BATCH,L).roll(1,dims=1).reshape(N,L)
                    ledger.put(key+'S.'+k,mask&(labels==2))
                    if which=='draw' and mode=='full':
                        for val,z in enumerate('KCS'):
                            if val!=2: ledger.put(key+z+'.'+k,mask&(labels==val))
                            ledger.put(key+'cost'+z+'.'+k,h[:,:,val]*mask)
            # Optional K/S mean costs on the five-sign cluster at matched doses.
            if mode!='full':
                for j,z in [(0,'K'),(2,'S')]: ledger.put(tag+'.draw.cost'+z+'.five',costs[:,:,j,0]*signs)
    for a in classes:
        for b in classes:
            if a>=b or a.split('.')[0]!=b.split('.')[0]: continue
            ledger.put('flip.'+a+'.'+b,classes[a]!=classes[b])
            ledger.put('flip5.'+a+'.'+b,(classes[a]!=classes[b])&signs)
    for side in ['both','in','out']:
        for k,mask in g.items():
            if k not in ['all','five','rest']+list(display(FIVE)): continue
            for i,col in enumerate(['total','any','which']):
                ledger.put('center.'+side+'.'+k+'.'+col,dat['center.'+side][:,:,i]*mask)
    for j in range(19): ledger.put(f'sham.{j:02d}',dat[f'sham.{j:02d}']*signs)
    log('ledger: counts & loss sums per poem; n columns',len(ledger.data))
    ledger.resample()
    log('poem_stats.tsv sha256',sha('poem_stats.tsv'))
    log('top eligible emitted',int((top==y).sum()),f'{100*float((top==y).double().mean()):.4f}%')
    require((bogus.reshape(-1,BATCH,L).roll(-1,1)==y.reshape(-1,BATCH,L)).all(),'mismatch')
    return ledger,classes

def ci(v):
    require(torch.isfinite(v).all(),'nonfinite interval')
    q=torch.quantile(v[1:],torch.tensor([.005,.995],dtype=DT))
    return float(q[0]),float(q[1])

def fmt(v,unit='',n=4):
    a,b=ci(v)
    return f'{v[0]:.{n}f}{unit} [{a:.{n}f}, {b:.{n}f}]'

def side_of(v,bar):
    a,b=ci(v)
    return 'above' if a>bar else 'below' if b<bar else 'overlap'

def report(ledger,classes):
    q=ledger
    log('\nD146 | D96 coordinates x D39 vote | tables R=released N=minimum-joint-norm P=orthogonal projection')
    log('99% marginal whole-poem paired percentile intervals, 5000 resamples seed 146010. Fractions in % except ratios. K dictionary / C benchmark census / S self / O nobody / T tie. Positive wins only, tie band 1e-9.')
    log('N per group:', ' '.join(f'{k[2:]}={int(q[k][0])}' for k in q.out if k.startswith('n.')))
    def frac(key,z,k='all'):
        # Mismatched masks have the same corpus totals but sampling in 64-poem blocks
        # would be needed for uncertainty, so never report mismatch intervals.
        return q.ratio(key+z+('' if k=='all' else '.'+k),'n.'+k)
    def basic(key):
        return ' '.join(f'{z}={int(q[key+z][0])}({100*frac(key,z)[0]:.4f}%)' for z in 'KCSOT')
    flags=[]; majority={}; p1=[]
    for mode in MODES:
        log('\nMODE',mode,'emitted targets')
        for r in REPS:
            tag=mode+'.'+r; key=tag+'.draw.'
            k,c,s=[100*frac(key,z) for z in 'KCS']
            ratio=frac(key,'S','five')/frac(key,'S','rest')
            tilde,br=[100*frac(key,'S',x) for x in ['~','⏎']]
            log(tag,basic(key))
            log(tag,'K',fmt(k,'%'),'C',fmt(c,'%'),'S',fmt(s,'%'),'K−C pp',fmt(k-c),'K−S pp',fmt(k-s),'bar 50.0%',side_of(k,50))
            log(tag,'S% five',fmt(100*frac(key,'S','five')),'rest',fmt(100*frac(key,'S','rest')),'ratio',fmt(ratio),'~',fmt(tilde),'⏎',fmt(br))
            log(tag,'S% of seven',fmt(100*frac(key,'S','seven')),'of words',fmt(100*frac(key,'S','words')),'seven hold % of S',fmt(100*q.ratio(key+'S.seven',key+'S')),'five hold % of S',fmt(100*q.ratio(key+'S.five',key+'S')))
            log(tag,'mean hurt nats',*(z+' '+fmt(frac(key,'cost'+z),n=6) for z in 'KCS'),'K−S',fmt(frac(key,'costK')-frac(key,'costS'),n=6))
            log(tag,'mean five hurt nats',*(z+' '+fmt(frac(key,'cost'+z,'five'),n=6) for z in 'KS'))
            log(tag,'open / late S',fmt(frac(key,'S','open')/frac(key,'S','late')),'愛你 / rest S',fmt(frac(key,'S','love')/frac(key,'S','nonlove')),'original ratio bar 1.5')
            if mode=='full':
                p1.extend([side_of(ratio,2),side_of(tilde,50),side_of(br,50)])
                majority[r]=side_of(k,50)
                log(tag,'point T1 K >=50%:',bool(k[0]>=50),'K largest:',bool(k[0]>max(c[0],s[0])))
                for name in ['five','rest','seven','words']+list(display(SEVEN)):
                    log(tag,'group',name,'n',int(q['n.'+name][0]),'K/C/S %',*(f'{100*frac(key,z,name)[0]:.4f}' for z in 'KCS'),'S % CI',fmt(100*frac(key,'S',name)),'K/C/S cost',*(f'{frac(key,"cost"+z,name)[0]:.6f}' for z in 'KCS'))
            key2=tag+'.two.'
            log(tag,'K vs S, no census vote',basic(key2),'K %',fmt(100*frac(key2,'K')),'S% five/rest/~ /⏎',*(f'{100*frac(key2,"S",name)[0]:.4f}' for name in ['five','rest','~','⏎']))
            if mode=='full':
                key3=tag+'.top.'; key4=tag+'.mismatch.'
                log(tag,'eligible top-1',basic(key3),'K %',fmt(100*frac(key3,'K')))
                log(tag,'mismatched',basic(key4),'S% five/rest/~ /⏎',*(f'{100*frac(key4,"S",name)[0]:.4f}' for name in ['five','rest','~','⏎']),'K/C/S cost',*(f'{frac(key4,"cost"+z)[0]:.6f}' for z in 'KCS'))
        for r,t in [('R','N'),('R','P'),('N','P')]:
            a=mode+'.'+r; b=mode+'.'+t; idx='.'.join(sorted([a,b]))
            ka,kb=a+'.draw.',b+'.draw.'
            log(mode,r+'→'+t,'flips',int(q['flip.'+idx][0]),fmt(100*q.ratio('flip.'+idx,'n.all'),'%'),'five flips',fmt(100*q.ratio('flip5.'+idx,'n.five'),'%'),'ΔK pp',fmt(100*(frac(kb,'K')-frac(ka,'K'))),'ΔS pp',fmt(100*(frac(kb,'S')-frac(ka,'S'))))
            trans=torch.bincount((classes[a]*5+classes[b]).flatten(),minlength=25).view(5,5)
            log(mode,r+'→'+t,'label flow KCSOT rows to KCSOT cols',trans.tolist())
    log('\nCENTER: average just five signs; raw log-probability hurt = any of five + conditional which, in nats. On nonsign targets the last split is not interpreted.')
    def cost(side,name,z='total'):
        return q.ratio('center.'+side+'.'+name+'.'+z,'n.'+name)
    for side in ['both','in','out']:
        for name in ['all','rest','five']+list(display(FIVE)):
            detail='' if name in ['all','rest'] else 'any '+fmt(cost(side,name,'any'),n=6)+' which '+fmt(cost(side,name,'which'),n=6)
            log('center',side,name,'total',fmt(cost(side,name),n=6),detail)
    actual=cost('both','five'); controls=torch.stack([q.ratio(f'sham.{i:02d}','n.five') for i in range(19)])
    beat=int((controls[:,0]<actual[0]).sum())
    log('signed direction controls on five (nats):',*(f'{a:.6f}' for a in controls[:,0]))
    log(f'center five {actual[0]:.6f} vs shams median {controls[:,0].median():.6f} max {controls[:,0].max():.6f}; beat {beat}/19')
    log('joint minus sum of separate costs (not path shares), five',fmt(actual-cost('in','five')-cost('out','five'),n=6))
    p3=[side_of(cost('both','~'),1),side_of(cost('both','⏎'),1),side_of(cost('both','five','which'),0)]
    flags=[all(x=='above' for x in p1),majority['R']=='below' and 'above' in [majority['N'],majority['P']],all(x=='above' for x in p3) and beat==19]
    opposite='below' in p1 or majority['R']=='above' or all(majority[r]=='below' for r in REPS) or 'below' in p3 or beat<19
    result='SUPPORTED' if all(flags) else 'PARTIALLY' if any(flags) else 'REFUTED' if opposite else 'UNRESOLVED'
    log('P1 each R/N/P: ratio vs 2, ~ and ⏎ vs 50%',p1,'pass',flags[0])
    log('P2 R below half but at least one N/P above',majority,'pass',flags[1])
    log('P3 sign center ~, ⏎ vs 1 nat, conditional vs 0',p3,'rank gate',beat==19,'pass',flags[2])
    log(f'D146 verdict {result} {sum(flags)}/3')
    marker('D146',result)

@torch.inference_mode()
def main():
    pre=identity('START')
    m=load(threads=1)
    require(torch.get_num_threads()==1 and m.embed.dtype==DT and m.embed.device.type=='cpu','CPU settings')
    log('D146, D39 & D96 | CPU',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'tensors',len(m.W))
    log('planning from D39-repl: projected 95% halfwidth 0.4321 pp, projected power >0.99 for a 1.5 pp departure at marginal 99%; see size.py')
    require(m.decode(m.encode(SEVEN))==SEVEN and m.vocab[1]=='＊','vocab')
    si=m.encode(FIVE)
    T,part,uncut,raw=build(m,si)
    marker('sampling')
    pages=corpus(m)
    marker('exact parity gate')
    parity(m,pages,uncut,raw)
    marker('forming matched interventions')
    models=interventions(m,T,part,si)
    dat=score(m,pages,models,si)
    marker('poem statistics')
    q,classes=tabulate(m,dat,si)
    report(q,classes)
    poem=m.generate('~',L,temperature=.85,seed=20261227)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('ritual stock seed 20261227, T=0.85, unedited except display ⏎ ␣:',display(poem))
    fresh=load(threads=1)
    same=sum(identical(fresh.W[k],w) for k,w in m.W.items())
    require(same==len(m.W) and identical(fresh.embed,m.embed) and identical(fresh.unembed,m.unembed),'modified stock')
    log(f'{same}/{len(m.W)} loaded tensors and stock effective tables unchanged, bias included')
    require(identity('END')==pre,'identity drift')
    log('ALL GATES PASS. elapsed seconds',f'{time.monotonic()-START:.2f}')
    marker('ALL GATES PASS')

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc(file=OUT)
        raise
    finally: OUT.close()
