"""D130. From this directory: dispatcher/dpy analyze.py
All outputs local. No parameter edits. Run afresh from seeds. See PREREG.md.
"""
import sys, os, math, hashlib, itertools, time, csv, warnings, contextlib
from pathlib import Path
from collections import defaultdict
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.common import load, poem, WDIR
from daughter import rms_norm as norm
import torch
import torch.nn.functional as F

WFILE = Path(WDIR) / 'model.safetensors'
WANT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
N, T, START, TEMP, B = 1536, 80, 1302712001, .85, 2000
D, H = 128, 64
SCALE = D**-.5
TOL = 1e-10
SIGNS = '~。，？！\n '
PANEL = '名歌聲心月'
WIDE = PANEL + '年花夢人風影'
COLS = ['N','O','G','S','N|open','logOdds','wideS','N_T1','S_T1']+list(PANEL[1:])+['log名/'+c for c in PANEL[1:]]
HEADS = ['L0H0','L0H1','L1H0','L1H1']
CASES = ['V','K','U','VK','VKU','head','cut','V2','K2','V6','K6']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def note(*parts):
    print(*parts, flush=True)
    print('%.1fs'%(time.monotonic()-clock), *parts, file=sys.stderr, flush=True)
def gen(seed): return torch.Generator().manual_seed(seed)
def num(x): return float(x)
def largest(x): return float(x.abs().max())
def key(l,i): return f'layers.{l}.heads.{i}'
def linear(h,k): return h @ W[k].T
def mlp(x,l):
    return x + linear(linear(norm(x), f'layers.{l}.first').relu(), f'layers.{l}.second')
def flip(x):
    # all 我 pages, then all 你 pages, with corresponding rows contiguous in each half
    return x.reshape(2,len(x)//2,*x.shape[1:]).flip(0).reshape_as(x)
def shifted(k): return torch.cat((F.pad(k[:,:-1,:H],(0,0,1,0)), k[:,:,H:]), -1)
def scores(h,n): return linear(h,n+'.q'), shifted(linear(h,n+'.k')), linear(h,n+'.v')

# The stock draw uses the merged distribution. Nothing in a fixed-page test uses the pointer.
def cache_generate(seeds):
    b=len(seeds); generators=[gen(s) for s in seeds]
    y=torch.zeros((b,T+1),dtype=torch.long)
    keys={n:torch.zeros(b,T+1,D) for n in (*[key(l,i) for l in range(2) for i in range(2)], 'pointer')}
    vals={n:torch.empty(b,T,D) for n in keys if n!='pointer'}
    def attend(h,n,i):
        k=linear(h,n+'.k')
        keys[n][:,t,H:]=k[:,H:]; keys[n][:,t+1,:H]=k[:,:H]
        q=linear(h,n+'.q')
        return (q[:,None,:] @ keys[n][:,:t+1].transpose(1,2)).squeeze(1)/math.sqrt(D) + W[f'position.{i}'][t,:t+1]
    test=[]
    for t in range(T):
        x=m.embed[y[:,t]]
        for l in (0,1):
            h=norm(x); add=0
            for i in (0,1):
                n=key(l,i); a=attend(h,n,i).softmax(-1)
                vals[n][:,t]=linear(h,n+'.v')
                add=add+linear((a[:,None,:]@vals[n][:,:t+1]).squeeze(1),n+'.o')
            x=mlp(x+add,l)
        h=norm(x); z=h@m.unembed.T+W['bias'][t]
        both=torch.cat((z,attend(h,'pointer',2)),-1).softmax(-1)
        p=both[:,:len(m.vocab)] + torch.zeros_like(z).scatter_add_(1,y[:,:t+1],both[:,len(m.vocab):])
        test.append(p[:2].clone())
        logits=p.log(); logits[:,1]=-torch.inf
        q=(logits/TEMP).softmax(-1)
        y[:,t+1]=torch.cat([torch.multinomial(row,1,generator=g) for row,g in zip(q.unbind(),generators)])
    mx=largest(torch.stack(test,1)-m.forward(y[:2,:T]).exp())
    assert mx<TOL, mx
    return y,mx

def generate():
    batches=[]; errs=[]
    for a in range(0,N,64):
        ids,err=cache_generate(range(START+a,START+a+64)); batches.append(ids); errs.append(err)
    y=torch.cat(batches)
    assert y.shape==(N,T+1) and (y[:,0]==0).all() and not (y==1).any()
    lines=[m.decode(r).replace('\n','⏎') for r in y.tolist()]
    Path('pages.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    assert torch.equal(y,torch.tensor([m.encode(line.replace('⏎','\n')) for line in Path('pages.txt').read_text().splitlines()]))
    for i in [0,N//2,N-1]: assert lines[i].replace('⏎','\n')==poem(m,START+i)
    note(f'generator PASS stock forward max abs={max(errs):.4g} over {2*len(errs)} pages x {T} queries; stock generate exact 3/3; pages.txt sha256 {sha("pages.txt")}')
    return y

def masked(logit):
    z=logit.clone(); z[...,1]=-torch.inf
    return z

def metrics(z):
    z=masked(z); p=(z/TEMP).softmax(-1); p1=z.softmax(-1)
    O=1.-p[...,signs].sum(-1)
    group=p[...,panel]; M=group[...,0]; total=group.sum(-1)
    base=z[...,panel]/TEMP
    wide_sum=p[...,wide].sum(-1)
    rows=[M,O,total/O,M/total,M/O,base[...,0]-base[...,1:].logsumexp(-1),M/wide_sum,
          p1[...,panel[0]],p1[...,panel[0]]/p1[...,panel].sum(-1)]
    rows.extend(group[...,1:].unbind(-1)); rows.extend((base[...,:1]-base[...,1:]).unbind(-1))
    assert len(rows)==len(COLS)
    return torch.stack(rows,-1)

class Paired:
    """Unmodified pages plus row-local switchboard; shape b x interventions x width."""
    def __init__(self,ids):
        self.ids=ids; self.t=ids.shape[1]-1
        self.data={}; self.base=[]
        x=m.embed[ids]
        for l in (0,1):
            self.base.append(x[:,-1:]); h=norm(x); add=0
            for i in (0,1):
                n=key(l,i); q,k,v=scores(h,n)
                # standard causal full pass; save only the read from the last position
                a=m._scores(h,n,i).softmax(-1)
                o=linear(a@v,n+'.o')
                self.data[l,i]=(q[:,-1:],k,v,o[:,-1:]); add=add+o
            x=mlp(x+add,l)
        self.z=norm(x[:,-1:])@m.unembed.T+W['bias'][self.t]
    def head(self,l,i,mode,directions=None,h=None):
        n=key(l,i); q,k,v,o=self.data[l,i]
        if mode=='base': return o
        if mode=='cut': return torch.zeros_like(o)
        if mode=='head': return flip(o)
        if h is not None:
            # Only when propagating from L0. Recipient history is unchanged.
            q=linear(h,n+'.q')
        lag=int(mode[-1]) if mode[-1].isdigit() else 1
        j=self.t-lag
        if j<0: return o   # excluded from summaries for that control
        s=(q @ k.transpose(1,2))*SCALE + W[f'position.{i}'][self.t,:self.t+1]
        if h is not None:
            dself=linear(h,n+'.k')[...,H:]-k[:,-1:,H:]
            s[...,-1]+=(q[...,H:]*dself).sum(-1)*SCALE
        def delta(x):
            d=flip(x)-x
            if directions is None: return d
            # recipient 我 gets the negative, recipient 你 gets the positive direction
            sign=torch.ones(len(x),1,1); sign[:len(x)//2]=-1
            return sign*directions[None,:,:]*d.norm(dim=-1,keepdim=True)
        if 'U' in mode:
            du=delta(k[:,self.t-1:self.t,H:])
            s[...,j]+=(q[...,H:]*du).sum(-1)*SCALE
        if 'K' in mode:
            dk=delta(k[:,-1:,:H])
            if dk.size(1)>1: s=s.expand(-1,dk.size(1),-1).clone()
            s[...,j+1]+=(q[...,:H]*dk).sum(-1)*SCALE
        a=s.softmax(-1); r=a@v
        if 'V' in mode:
            dv=delta(v[:,self.t-1:self.t])
            r=r+a[...,j:j+1]*dv
        if h is not None:
            r=r+a[...,-1:]*(linear(h,n+'.v')-v[:,-1:])
        return linear(r,n+'.o')
    def run(self,l,i,mode,directions=None):
        # l=-1 switches each head's access to history in both layers.
        if l==1: x=self.base[1]
        else:
            a=[self.head(0,u,mode if l==-1 or i==u else 'base',directions) for u in (0,1)]
            x=mlp(self.base[0]+(a[0]+a[1]),0)
        if l==1:
            a=[self.head(1,u,mode if u==i else 'base',directions) for u in (0,1)]
        else:
            a=[self.head(1,u,mode if l==-1 else 'prop',h=norm(x)) for u in (0,1)]
        x=norm(mlp(x+(a[0]+a[1]),1))
        if directions is not None:
            z=x@m.unembed[panel].T+W['bias'][self.t,panel]
            return (z/TEMP).softmax(-1)[...,0]
        return (x@m.unembed.T+W['bias'][self.t]).squeeze(1)

def slow(ids,l0,i0,mode):
    # Independent materialization: whole value and key tensors, all query rows.
    # Only the edited row is written back; no score-delta shortcut or KV cache.
    x=m.embed[ids]; t=x.size(1)-1
    for l in (0,1):
        h=norm(x); add=0
        for i in (0,1):
            n=key(l,i); v=linear(h,n+'.v'); old=linear(m._scores(h,n,i).softmax(-1)@v,n+'.o')
            if l==l0 and i==i0:
                if mode=='cut': old[:,-1]=0
                elif mode=='head': old[:,-1]=flip(old[:,-1])
                else:
                    q=linear(h[:,-1],n+'.q'); raw=linear(h,n+'.k')
                    a=raw.clone(); a[:,1:,:H]=raw[:,:-1,:H]; a[:,0,:H]=0
                    j=t-(int(mode[-1]) if mode[-1].isdigit() else 1)
                    if j>=0:
                        if 'V' in mode: v[:,j]+=flip(v[:,t-1])-v[:,t-1]
                        if 'K' in mode: a[:,j+1,:H]+=flip(raw[:,t-1,:H])-raw[:,t-1,:H]
                        if 'U' in mode: a[:,j,H:]+=flip(raw[:,t-1,H:])-raw[:,t-1,H:]
                    sc=(q[:,None,:]*a).sum(-1)/math.sqrt(D)+W[f'position.{i}'][t,:t+1]
                    old[:,-1]=linear((sc.softmax(-1)[...,None]*v).sum(1),n+'.o')
            add=add+old
        x=mlp(x+add,l)
    return norm(x[:,-1])@m.unembed.T+W['bias'][t]

def gate(pair):
    ids=pair.ids; cache={}; full=m.forward(ids,cache).exp()[:,-1]
    cp=cache['copy'][:,-1]
    v=full-torch.zeros_like(full).scatter_add_(1,ids,cp)
    v=v/v.sum(1,keepdim=True)
    err=largest(v-pair.z.squeeze(1).softmax(-1))
    return err

def direct_gate(ids):
    # Split pages into pairs and compute slow checks for every edit type and head.
    pair=Paired(ids); errors=[]
    for l,i in itertools.product(range(2),repeat=2):
        for case in CASES:
            a=masked(pair.run(l,i,case)); b=masked(slow(ids,l,i,case))
            errors.append(largest((a/TEMP).softmax(-1)-(b/TEMP).softmax(-1)))
    return max(errors),len(errors)*len(ids)

def assess(y):
    sel=((y[:,1:T-1]==I)|(y[:,1:T-1]==Y)) & (y[:,2:T]==DE)
    poemid,tt=sel.nonzero(as_tuple=True); tt=tt+2
    n=len(tt); src=y[poemid,tt-1]; mine=src==I
    first=torch.ones(n,dtype=torch.bool); first[1:]=poemid[1:]!=poemid[:-1]
    no_prior=~((y[poemid]==panel[0])&(torch.arange(T+1)[None,:]<tt[:,None])).any(-1)
    print('sites per original pronoun (including all repeats, one next-token opportunity required)')
    for mask,label in [(mine,'我的'),(~mine,'你的'),(tt>0,'all')]:
        print(label,'sites',int(mask.sum()),'poems',poemid[mask].unique().numel(),'distinct stems',len({tuple(y[a,:b-1].tolist()) for a,b in zip(poemid[mask].tolist(),tt[mask].tolist())}))
    enough=min(poemid[mine].unique().numel(),poemid[~mine].unique().numel())>=300
    print('source representation gate >=300 poems per group:',enough)
    assert (src==I).logical_or(src==Y).all() and (y[poemid,tt]==DE).all()
    arms=['base','allcut']+[head+'.'+case for head in HEADS for case in CASES]
    results={name:torch.empty(n,2,len(COLS)) for name in arms}
    rng=gen(13028); dirs={}
    for l in range(2):
        for c,d in [('V',D),('K',H)]:
            dirs[l,c]=F.normalize(torch.randn(64,d,generator=rng),dim=-1)
    randoms={lc:torch.empty(n,64) for lc in dirs}
    errors=defaultdict(float); checks=0
    done=0
    chosen=sorted(set([int(tt.min()),int(tt.max()),int(tt.median())]))
    for t in sorted(tt.unique().tolist()):
        for ix in torch.where(tt==t)[0].split(48):
            a=y[poemid[ix],:t+1].clone(); b=a.clone(); a[:,-2]=I; b[:,-2]=Y
            ids=torch.cat([a,b]); assert ((a!=b).sum(1)==1).all()
            assert (torch.where(mine[ix,None],a,b)==y[poemid[ix],:t+1]).all()
            pair=Paired(ids)
            errors['vocab_vs_native']=max(errors['vocab_vs_native'],gate(pair))
            if t in chosen:
                err,k=direct_gate(torch.cat([a[:2],b[:2]])); checks+=k
                errors['direct_edits']=max(errors['direct_edits'],err); chosen.remove(t)
            z=pair.z.squeeze(1); base=metrics(z)
            ident=pair.run(-1,0,'VKU')
            errors['all_VKU_endpoint']=max(errors['all_VKU_endpoint'],largest(ident-flip(z)))
            def store(label,q):
                results[label][ix]=q.reshape(2,len(ix),-1).transpose(0,1)
            store('base',base)
            cut=pair.run(-1,0,'cut'); store('allcut',metrics(cut))
            errors['allcut_pronoun_null']=max(errors['allcut_pronoun_null'],largest(cut-flip(cut)))
            for l,i in itertools.product((0,1),repeat=2):
                for case in CASES:
                    store(f'L{l}H{i}.'+case,metrics(pair.run(l,i,case)))
            for (l,c),d in dirs.items():
                s=pair.run(l,0,c,d)
                # split into recipient 我 and recipient 你
                u,v=(s-base[:,3:4]).chunk(2)
                randoms[l,c][ix]=(v-u)*.5
                # Reproduce the true signed delta with sample-specific norm and direction
                # for a single pair (and both orientations) on the first batch.
                if done==0:
                    pp=Paired(torch.cat((a[:1],b[:1])))
                    data=pp.data[l,0]
                    vec=data[2][:,-2] if c=='V' else data[1][:,-1,:H]
                    target=F.normalize(vec[0:1]-vec[1:],dim=-1)
                    er=largest(pp.run(l,0,c,target)[:,0]-metrics(pp.run(l,0,c))[:,3])
                    errors['direction_recovery']=max(errors['direction_recovery'],er)
            done+=len(ix)
    assert done==n and not chosen
    assert all(torch.isfinite(a).all() for a in [*results.values(),*randoms.values()])
    errors['N=OGS']=max(largest(a[:,:,0]-a[:,:,1:4].prod(-1)) for a in results.values())
    print('gates max abs (all VKU reports logits; direct edits probabilities on',checks,'recipient/head/case rows)')
    for k,v in errors.items(): print(k,f'{v:.6g}')
    assert max(errors.values())<TOL, errors
    note('paired reader, patch endpoints, negative control and direct recomputation PASS')
    return poemid,tt,mine,first,no_prior,results,randoms,enough


def save(y,pid,t,mine,results):
    import gzip, io
    # One row per site; suffix is the recipient, not the donor. Panels always in COLS order.
    with gzip.GzipFile('sites.tsv.gz','wb',mtime=0) as fp, io.TextIOWrapper(fp,encoding='utf8',newline='') as txt:
        out=csv.writer(txt,delimiter='\t',lineterminator='\n')
        cols=['seed','t','native','prefix']
        for label in results:
            for src in ['我','你']:
                cols.extend(f'{label}:{src}:{c}' for c in (COLS if label=='base' else COLS[:4]))
        out.writerow(cols)
        vals={k:r[:,:,:len(COLS) if k=='base' else 4].flatten(1).tolist() for k,r in results.items()}
        for j,(p,tm) in enumerate(zip(pid.tolist(),t.tolist())):
            pre=m.decode(y[p,:tm+1].tolist()).replace('\n','⏎')
            row=[START+p,tm,'我' if mine[j] else '你',pre]
            for label,rs in vals.items():
                if (label.endswith('6') and tm<6): row.extend(['']*len(rs[j]))
                else: row.extend(f'{x:.12g}' for x in rs[j])
            assert len(row)==len(cols); out.writerow(row)
    print('sites.tsv.gz sha256',sha('sites.tsv.gz'),'headers label:recipient:measure; t from 0; unscored controls blank')


def stat(x):
    # resample arrays store empirical estimate first, then whole-poem replicates
    assert x.ndim==1 and len(x)==B+1
    a,b=torch.quantile(x[1:],torch.tensor([.005,.995])).tolist()
    return (float(x[0]),a,b)

def fmt(x):
    z,a,b=stat(x); return f'{z:+.6f} [{a:+.6f},{b:+.6f}]'

def report(tag,x,cols=('N','O','G','S')):
    print(tag,' '.join(f'{c}={fmt(x[:,COLS.index(c)])}' for c in cols))

def factors(my,your):
    a=my[:,1:4]; b=your[:,1:4]; r=torch.zeros_like(a)
    for order in itertools.permutations(range(3)):
        state=b.clone()
        for j in order:
            old=state.prod(1); state[:,j]=a[:,j]; r[:,j]+=state.prod(1)-old
    r/=6
    assert largest(r.sum(1)-(my[:,0]-your[:,0]))<TOL
    return r

def summarize(y,pid,t,mine,first,no_prior,results,randoms,enough):
    save(y,pid,t,mine,results)
    # Fixed seed cluster bootstrap: normalize by the resampled number of sites in each panel.
    draw=torch.randint(N,(B,N),generator=gen(13027)); weights=torch.zeros(B+1,N)
    weights[0]=1.; weights[1:].scatter_add_(1,draw,torch.ones(B,N))
    n=len(pid)
    def sums(x):
        z=torch.zeros((N,)+x.shape[1:]); z.index_add_(0,pid,x); return z
    def mean(x,sub=None):
        if sub is None: sub=torch.ones(n,dtype=torch.bool)
        mass=weights@sums(sub.double()); assert float(mass.min())>0
        return ((weights@sums(x.reshape(n,-1)*sub[:,None]))/mass[:,None]).reshape((B+1,)+x.shape[1:])
    raw=results['base']; my,your=raw.unbind(1); gap=my-your; full=mean(gap)
    groups=[]
    print('\nCOPY OFF. All endpoints = means of site probabilities, not ratios of means.')
    print('N=P(名) O=P(non-sign) G=P(panel | non-sign) S=P(名 | panel); logOdds=ln[P(名)/P(歌聲心月)]')
    print('panel',PANEL,'wide',WIDE,'T1 masked; signs',repr(SIGNS))
    print('native | read as | sites | poems | '+' '.join(COLS))
    for label,sub in [('my-source',mine),('your-source',~mine),('pooled',t>0),('first',first),('no_prior_名',no_prior)]:
        g=mean(raw,sub); groups.append(g)
        for i,c in enumerate(['我的','你的']):
            print(f'{label} | {c} | {int(sub.sum())} | {len(pid[sub].unique())} |',' '.join(f'{v:.6f}' for v in g[0,i].tolist()))
        diff=g[:,0]-g[:,1]
        report(label+' paired 我−你',diff,('N','O','G','S','N|open','logOdds'))
        report(label+' alternatives',diff,('wideS','N_T1','S_T1'))
        print(label,'positive site shares',*(f'{c}={num((gap[sub,j]>0).double().mean()):.6f}' for j,c in enumerate(COLS[:4])))
    ig,yg=groups[:2]
    observational=ig[:,0]-yg[:,1]; paired=((ig[:,0]-ig[:,1])+(yg[:,0]-yg[:,1]))*.5
    context=ig.mean(1)-yg.mean(1)
    assert largest(observational-paired-context)<TOL
    report('unmatched native',observational); report('equal-source within-page',paired); report('context difference',context)
    print('equally weighted within-page vs context are an exact decomposition on both endpoints and replicates')
    report('pooled paired other probabilities',full,tuple(PANEL[1:]))
    report('pooled paired individual log ratios',full,tuple(COLS[-4:]))
    print('individual mean log ratios positive',int((full[0,-4:]>0).sum()),'of 4')
    f=mean(factors(my,your))
    print('pooled N difference by factor (six orders, sitewise) O',fmt(f[:,0]),'G',fmt(f[:,1]),'S',fmt(f[:,2]),'sum',fmt(f.sum(1)))
    # A randomized null for the name-choice bar, with a power/scale check under a shift.
    # The sign flips are shared within a poem even where its sites include both source types.
    # Evaluate threshold and native-group positivity by clustered large-sample lower bounds
    # for the randomized scale check ONLY. All actual decisions use percentile resampling.
    sign=torch.randint(2,(B,N),generator=gen(13029))*2.-1.
    sign=sign.double(); pooled_null=(sign@sums(gap[:,3]))/n
    def stress(offset):
        ok=pooled_null+offset>=.02
        for sub in [mine,~mine]:
            scores=sums(sub*gap[:,3]); cnt=sums(sub.double())
            v=(sign@scores)/cnt.sum()
            var=(((scores.square().sum()-2*v*(sign@(scores*cnt))+v.square()*cnt.square().sum())*N/(N-1))/cnt.sum().square()).clamp_min(0)
            ok &= v+offset>2.575829304*var.sqrt()
        return int(ok.sum())
    print('statistical scale check only: 2000 random poem-sign flips, seed 13029; POOLED 0.02 bar alone',int((pooled_null>=.02).sum()),'shift +0.04',int((pooled_null+.04>=.02).sum()))
    print('also approximating two subgroup lower bounds by cluster normal 99% ONLY in scale check, null passes',stress(0.),'shift passes',stress(.04),'not model outcomes')
    print('bootstrap 99% half-widths',*(f'{c}={(stat(full[:,j])[2]-stat(full[:,j])[1])/2:.6f}' for j,c in enumerate(COLS[:4])))
    A=bool(full[0,0]>=.03 and min(stat((g[:,0]-g[:,1])[:,0])[1] for g in (ig,yg))>0)
    Btest=bool(full[0,3]>=.02 and min(stat((g[:,0]-g[:,1])[:,3])[1] for g in (ig,yg))>0)
    print('\nTRANSFER. V=previous value; K=shifted first half in self key; U=own second half at previous; VKU=all three.')
    print('Patch δ reported as mean of (我−我_with_你) and (你_with_我−你). Positive = donor 我 pushes upward. head = whole output swap.')
    print('suffix 2 or 6: apply donor−recipient delta at that earlier source lag; 6 restricted to t>=6 n=',int((t>=6).sum()))
    effects={}; mirrors={}; shared={}; long=t>=6
    for h in HEADS:
        for mode in CASES:
            vals=results[h+'.'+mode]
            if mode=='cut':
                z=mean(raw-vals); shared[h]=z.mean(1)
                continue
            d=vals-raw; d[:,0]*=-1
            delta=d.mean(1)
            sub=long if mode.endswith('6') else None
            z=mean(d[:,:,:9],sub); s=z.mean(1); effects[h,mode]=s; mirrors[h,mode]=z
            report(h+' '+mode,s)
            if mode in ('V','K','VKU'):
                report('    你的 → 我的 internal (我 donor)',z[:,1],('N','O','S'))
                report('    我的 → 你的 internal (你 donor; loss)',z[:,0],('N','O','S'))
                report('    my-source',mean(delta[:,:4],mine),('N','O','S'))
                report('    your-source',mean(delta[:,:4],~mine),('N','O','S'))
                report('    robustness',s,('N|open','logOdds','wideS','S_T1'))
                if mode in ('V','K'): report('    same long subset, correct position',mean(delta[:,:4],long),('N','O','S'))
                print('    individual log-ratio effects',*(f'{name}={num(delta[:,j].mean()):+.6f}' for j,name in enumerate(COLS[-4:],len(COLS)-4)))
    print('\nLOCATION AND SPECIFICITY for S; paired comparison with |other head| and |lag2|. Random lengths matched before attention, not matched output sizes.')
    transfers={}
    with open('directions.tsv','w',encoding='utf8') as file:
        print('head\tchannel\trandom_draw\tmean_S_transfer',file=file)
        for l,c in randoms:
            h=f'L{l}H0'; k=(h,c); other=effects[f'L{l}H1',c][:,3]; bad=effects[h,c+'2'][:,3]
            z=effects[k][:,3]; two=mirrors[k][:,:,3]; null=randoms[l,c].mean(0)
            for j,v in enumerate(null): print(h,c,j,f'{num(v):+.12g}',sep='\t',file=file)
            wins=int((z[0].abs()>null.abs()).sum())
            sign=1 if z[0]>=0 else -1
            vshead=z*sign-other.abs(); vswrong=z*sign-bad.abs()
            passed=bool(sign*z[0]>=.015 and min(stat(sign*two[:,i])[1] for i in [0,1])>0 and stat(vshead)[1]>0 and stat(vswrong)[1]>0 and wins>=61)
            transfers[k]=sign if passed else 0
            print(h,c,'S',fmt(z),'|random| median %.6f max %.6f'%(num(null.abs().median()),num(null.abs().max())),f'beat {wins}/64', 'aligned−|H1|',fmt(vshead),'aligned−|lag2|',fmt(vswrong),'call',{-1:'OPPOSITION',0:'NO PASS',1:'POSITIVE'}[transfers[k]])
    print('directions.tsv sha256',sha('directions.tsv'))
    print('\nCOMMON EFFECT intact minus zero at 的, NOT transfers; same endpoints, earlier states preserved.')
    shared['all']=mean((raw-results['allcut']).mean(1))
    for h,s in shared.items():
        report(h+' intact−cut',s,('N','O','G','S','N|open'))
        arm='allcut' if h=='all' else h+'.cut'
        report(h+' remaining paired gap',mean(results[arm][:,0,:4]-results[arm][:,1,:4]))
        if h in ('L0H0','L1H0'):
            low=stat(s[:,1])[1]; _,a,b=stat(s[:,3]); flag=bool(low>.01 and -.01<a and b<.01 and all(transfers[h,c]==0 for c in 'VK'))
            print(h,'opening-only brake',flag)
    v=effects['L0H0','V'][:,3]; k=effects['L0H0','K'][:,3]
    print('L0H0 V minus half text S',fmt(v-.5*full[:,3]),'V minus |K| S',fmt(v-k.abs()))
    if abs(num(full[0,3]))>.01: print('L0H0 V / text S point ratio %.6f'%num(v[0]/full[0,3]))
    C=bool(Btest and transfers['L0H0','V']==1 and v[0]>=.5*full[0,3] and v[0]>abs(k[0]))
    Dtest=all(-.01<stat(effects['L1H0',c][:,3])[1] and stat(effects['L1H0',c][:,3])[2]<.01 for c in ['V','K','VKU'])
    print('\nRULES: A N>=0.03 + source lower bounds positive. B S>=0.02 + source lower bounds positive. C L0H0 major V including >=0.015 and 61/64. D L1H0 V K VKU inside ±0.01.')
    calls=[A,Btest,C,Dtest]
    for name,test in zip('ABCD',calls): print(name,'PASS' if test else 'FAIL')
    tally=sum(calls); verdict='SUPPORTED' if tally==4 else ('REFUTED' if not tally else 'PARTIALLY SUPPORTED')
    print('D130 registered verdict',verdict if enough else 'INSUFFICIENT SOURCES',f'{tally}/4')


def main():
    global clock,m,W,DE,I,Y,panel,wide,signs
    clock=time.monotonic(); torch.set_default_dtype(torch.float64)
    before=sha('PREREG.md'); check=sha(WFILE)
    note('D130 | 我的 vs 你的 at 的 | D82 follow-up | 2026-12-27 | EIM-1')
    print('PREREG.md before',before,'analyze.py',sha(__file__))
    print('weights sha256 before',check); assert check==WANT
    m=load(threads=1); W=m.W
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    assert m.embed.shape==(384,D) and m.id['＊']==1 and m.id['~']==0
    assert all(c in m.id for c in '我你的'+WIDE+SIGNS)
    I,Y,DE=m.encode('我你的'); signs=m.encode(SIGNS); panel=m.encode(PANEL); wide=m.encode(WIDE)
    print('CPU float64 threads=1 torch',torch.__version__,'tolerance',TOL)
    note('stock bare ~ T=0.85 draws',T,'poems',N,'seeds',START,'..',START+N-1,'mask id 1; 99% paired bootstrap',B,'seed 13027; random directions seed 13028')
    y=generate(); fields=assess(y); summarize(y,*fields)
    Path('poem.txt').write_text(poem(m,20261227),encoding='utf8')
    print('separate ritual stock poem.txt seed 20261227 sha256',sha('poem.txt'))
    print('weights sha256 after',sha(WFILE),'PREREG.md after',sha('PREREG.md'))
    assert before==sha('PREREG.md') and check==sha(WFILE)
    note('DONE: checks PASS, weights and prereg unchanged.')

if __name__=='__main__':
    assert Path.cwd()==HERE
    with torch.inference_mode(), open('output.txt','w',encoding='utf8',buffering=1) as f, contextlib.redirect_stdout(f):
        main()
