"""D127. Run in this directory: dispatcher/dpy analyze.py
Paired path interventions and exact conditional shuffle means. All output is local.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib
import gzip
import json
import time
import os
import traceback

RUN = Path(__file__).resolve().parent
assert Path.cwd() == RUN
sys.path.insert(0, str(RUN.parents[1]))
from tools.common import load, WDIR, poem
from daughter import Daughter, rms_norm
import torch as t
import torch.nn.functional as F

START = time.monotonic()
WEIGHT = Path(WDIR) / 'model.safetensors'
REG = RUN / 'PREREG.md'
W_PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG_PIN = '6aad78788599c5377e77760a7cf3cb8394fde2809d9b25814ad0a6e858d55ff3'
ARCHIVES = {
    'calibration': ('20261224-wave4-D26/corpus.jsonl.gz', 26000001,
                    '4bf375461793ae262a0c22bc71847e7ecb7c20eeaf3157ac65d8ede03961702f'),
    'independent': ('20261225-burn-D26-repl/fresh.jsonl.gz', 1726030001,
                    'f927984137853491f48e1be635127b754b1e2a666cc8d58102ee2a9fe1b8ba12')}
N = 20000
TEMP = .85
DT = t.float64
EPS = 1e-10
BOOT, SEED = 3000, 1272026
MODES = ['full', 'held', 'locked', 'off']
PATCH = {'A':[97], 'B':[101], 'J':[97,101]}
GROUPS = ['all','first','repeat','yes','other']
DIRECTIONS = ['R','K','H']


def progress(*args):
    print(f'{time.monotonic()-START:.1f}s', *args, flush=True)


def log(*args):
    print(*args, file=report)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pins(label):
    w, p = sha(WEIGHT), sha(REG)
    log(label, 'model.safetensors sha256', w)
    log(label, 'PREREG.md sha256', p)
    assert (w,p) == (W_PIN,REG_PIN)


def read(name):
    rel, seed, pin = ARCHIVES[name]
    path = RUN.parent / rel
    assert sha(path) == pin
    with gzip.open(path, 'rt', encoding='utf8') as f:
        texts = [json.loads(line) for line in f]
    ids = t.tensor([m.encode(txt) for txt in texts], dtype=t.long)
    assert ids.shape == (N,81) and (ids[:,0]==m.id['~']).all() and not (ids==1).any()
    probes = [0,N//4,N//2,3*N//4,N-1]
    hits = sum(poem(m,seed+i,temperature=TEMP)==texts[i] for i in probes)
    log(name, rel, 'sha256', pin)
    log(f'  {N} stock poems seeds {seed}..{seed+N-1}, prompt ~ + 80, T={TEMP}, stock generate {hits}/{len(probes)} spread seeds exact')
    assert hits == len(probes)
    return ids


def layer(x, idx, silence=False):
    # Compute the two parallel heads before the ReLU layer. Return the hidden
    # activations and final residual. Silence sender in activation space only.
    h = rms_norm(x)
    writes = []
    for i in range(2):
        key = f'layers.{idx}.heads.{i}'
        a = m._scores(h,key,i).softmax(-1)
        writes.append(F.linear(a @ F.linear(h,W[key+'.v']), W[key+'.o']))
    y = x + (writes[0] + writes[1])
    act = F.linear(rms_norm(y), W[f'layers.{idx}.first']).relu()
    if silence:
        assert idx==0
        act[...,25] = 0
    return y + F.linear(act,W[f'layers.{idx}.second']), act


def states(ids):
    # Reuse the L0 computation. Recompute the entire L1 from each L0 stream.
    x0, a0 = layer(m.embed[ids],0)
    d0 = x0 - a0[...,25,None] * W['layers.0.second'][:,25]
    return layer(x0,1), layer(d0,1), a0[...,25]


def sampler(lp):
    z = lp.clone()
    z[...,1] = -t.inf
    return (z / TEMP).softmax(-1)


class Sites:
    def __init__(self, ids):
        self.ids = ids
        self.i,self.pos = (ids==TING).nonzero(as_tuple=True)
        self.rows = t.arange(len(self.pos))
        self.words = ids[self.i]
        self.mask = t.arange(ids.shape[1])[None,:] > self.pos[:,None]
        self.bias = W['position.2'][self.pos,:ids.shape[1]]
        self.past = t.where(ids==TING,t.arange(ids.shape[1]), -1).cummax(1).values[self.i,self.pos-1]
        self.prev = t.where(self.past<0,-1,(ids[self.i,self.past+1]==JIAN).long())

    def at(self,x):
        return x[self.i,self.pos]

    def keys(self,f):
        key = F.linear(f,W['pointer.k'])
        shifted = t.cat((F.pad(key[:,:-1,:64],(0,0,1,0)),key[:,:,64:]),-1)
        return shifted[self.i]

    def read(self,z,host_keys=None,clean_keys=None):
        # The late MLP on a previous token can affect this prediction ONLY by
        # changing a pointer key. Replace all such keys in the two controls.
        f = rms_norm(z)
        current = self.at(f)
        logits = F.linear(current,m.unembed) + W['bias'][self.pos]
        q = F.linear(current,W['pointer.q']) / (128**.5)
        keys = self.keys(f)
        now = keys[self.rows,self.pos,64:]
        def project(k):
            score = t.bmm(k,q.unsqueeze(-1)).squeeze(-1) + self.bias
            return score.masked_fill(self.mask, -t.inf)
        def dist(s):
            mass = t.cat((logits,s),-1).softmax(-1)
            prob = mass[:,:384].scatter_add(1,self.words,mass[:,384:])
            return sampler(prob.log())
        def hold(k):
            # Unchanged first half at t (comes from t-1), live second half.
            s = project(k)
            delta = now - k[self.rows,self.pos,64:]
            s[self.rows,self.pos] += (q[:,64:]*delta).sum(1)
            return dist(s)
        out = {'full':dist(project(keys)), 'off':sampler(logits)}
        out['held'] = out['full'] if host_keys is None else hold(host_keys)
        if clean_keys is None:
            out['locked'] = out['held']
        else:
            out['locked'] = hold(clean_keys)
        return out,keys


def measure_batch(ids,check=False):
    s = Sites(ids)
    C,D,a0 = states(ids)
    cp,kc = s.read(C[0])
    dp,kd = s.read(D[0],clean_keys=kc)
    probs = {'C':cp, 'D':dp}
    out = dict(pos=s.pos,previous_pos=s.past,previous_seen=s.prev,n25=s.at(a0))
    for j in PATCH['J']:
        out[f'C_n{j}'] = s.at(C[1])[...,j]
        out[f'D_n{j}'] = s.at(D[1])[...,j]
    for lab,cols in PATCH.items():
        delta = F.linear(C[1][...,cols]-D[1][...,cols],W['layers.1.second'][:,cols])
        probs['R'+lab],_ = s.read(D[0]+delta,kd,kc)
        # Clean-host held and locked keys are identical by construction.
        probs['K'+lab],_ = s.read(C[0]-delta,kc)
    if check:
        ident,_ = s.read(C[0] + F.linear(C[1][...,PATCH['J']]-C[1][...,PATCH['J']],W['layers.1.second'][:,PATCH['J']]),kc)
        check_reader(s,probs,ident)
    for mode in MODES:
        c,d = cp[mode][:,JIAN],dp[mode][:,JIAN]
        out[mode+'_C'] = c.clone()
        out[mode+'_D'] = d.clone()
        for lab in PATCH:
            out[mode+'_R'+lab] = probs['R'+lab][mode][:,JIAN]-d
            out[mode+'_K'+lab] = c-probs['K'+lab][mode][:,JIAN]
    return s.i,out


class Edit(dict):
    # For validation only: intervene on stock cache assignment before the
    # actual output projection, not by adding a write to a final residual.
    def __init__(self, dirty, donor=None, cols=None, current=False):
        self.dirty,self.donor,self.cols,self.current = dirty,donor,cols,current
    def __setitem__(self,key,value):
        if key=='layers.0.mlp' and self.dirty:
            value[...,25]=0
        if key=='layers.1.mlp' and self.donor is not None:
            sl = slice(-1,None) if self.current else slice(None)
            value[:,sl,self.cols]=self.donor[key][:,sl,self.cols]
        super().__setitem__(key,value)


class ControlReader(Daughter):
    """Stock forward except pointer: last-row inference on a truncated prefix.
    For the locked control, replace earlier normalized states before stock QK;
    for off, remove all position logits. This is separate from Sites.read.
    """
    mode = 'save'
    def _scores(self,x,name,index):
        if name=='pointer':
            if self.mode=='save':
                self.clean = x.clone()
            elif self.mode=='locked':
                x = t.cat([self.clean[:,:-1],x[:,-1:]],dim=1)
            elif self.mode=='off':
                return t.full((1,x.shape[1],x.shape[1]),-t.inf,dtype=x.dtype)
        return super()._scores(x,name,index)


def check_reader(s,probs,ident):
    err = {mode:0.0 for mode in MODES}
    err['self'] = max((ident[mode]-probs['C'][mode]).abs().max().item() for mode in MODES)
    ref = ControlReader(W,{'config':m.c,'vocab':m.vocab})
    assert len(s.pos)>=32
    seen = 0
    for row,(b,pos) in enumerate(zip(s.i.tolist(),s.pos.tolist())):
        ids = s.ids[b:b+1,:pos+1]
        c,d = Edit(False),Edit(True)
        m.forward(ids,c)
        m.forward(ids,d)
        ref.mode='save'
        ref.forward(ids)
        for mode in MODES:
            ref.mode=mode
            stock = m if mode in ['full','held'] else ref
            hooks = {'C':Edit(False),'D':Edit(True)}
            for lab,cols in PATCH.items():
                hooks['R'+lab]=Edit(True,c,cols,mode=='held')
                hooks['K'+lab]=Edit(False,d,cols,mode=='held')
            for k,hook in hooks.items():
                target = sampler(stock.forward(ids,hook)[0,-1])
                err[mode]=max(err[mode],(target-probs[k][mode][row]).abs().max().item())
                seen+=1
    log(f'Reader vs individually truncated forward: {len(s.pos)} prefixes, {seen} distributions, C D and all receiver swaps both ways; full/held stock, locked/off pointer control subclass')
    log('Max absolute probability errors', ' '.join(f'{k}={v:.3e}' for k,v in err.items()))
    assert max(err.values()) < 1e-9


def measure(which):
    pages = read(which)
    eligible = (pages[:,:-1]==TING).any(1).nonzero().flatten()
    anchor = which=='calibration'
    if anchor:
        eligible = eligible[:400]
    progress(which, 'eligible poems used',len(eligible))
    pieces=[]
    for k, pid in enumerate(eligible.split(40)):
        ids = pages[pid,:-1]
        last = int((ids==TING).nonzero()[:,1].max())
        b,part = measure_batch(ids[:,:last+1],anchor and k==0)
        part['pid'] = pid[b]
        part['seed'] = pid[b]+ARCHIVES[which][1]
        part['wrote'] = (pages[pid[b],part['pos']+1]==JIAN).long()
        pieces.append(part)
        if k and k%50==0:
            progress(which, 'batches complete', k)
    data = {key:t.cat([part[key] for part in pieces]) for key in pieces[0]}
    assert all(t.isfinite(v).all() for v in data.values())
    assert len(data['pid']) == int((pages[eligible,:-1]==TING).sum())
    n=0
    for pid, words in zip(eligible.tolist(),pages[eligible].tolist()):
        prev=-1
        for i,ch in enumerate(words[:-1]):
            if ch==TING:
                expected = -1 if prev==-1 else int(words[prev+1]==JIAN)
                assert (int(data['pid'][n]),int(data['pos'][n]),int(data['previous_pos'][n]),int(data['previous_seen'][n]))==(pid,i,prev,expected)
                n+=1
                prev=i
    assert n==len(data['pid']) and int((data['previous_seen']==-1).sum())==len(eligible)
    log(f'{which}: {n} eligible 聽 positions in {len(eligible)} poems; every t=0..79 irrespective of follower. Sequential label, coverage, finite checks PASS')
    return data


def calibrate(d):
    T = (d['full_C']-d['full_D']).mean().item()
    assert len(d['pid'])==851
    for lab,expected in [('A',('+0.00269332','+0.00240451','+5.852')),('B',('-0.00261449','-0.00233005','-5.676'))]:
        r,k = [d['full_'+direction+lab].mean().item() for direction in 'RK']
        obs=(f'{r:+.8f}',f'{k:+.8f}',f'{50*(r+k)/T:+.3f}')
        log('D79 anchor: first 400 eligible |',f'n{PATCH[lab][0]} R={obs[0]} K={obs[1]} H/T={obs[2]}%')
        assert obs==expected
    log('D79 exact printed calibration PASS; not pooled.')
    progress('reader and calibration gates passed')


def save_events(d):
    path = RUN/'events.tsv.gz'
    with path.open('wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='',compresslevel=4) as f:
        f.write(('\t'.join(d)+'\n').encode())
        for row in zip(*(v.tolist() for v in d.values())):
            f.write(('\t'.join(map(str,row))+'\n').encode())
    log('Independent event table',path.name,'sha256',sha(path))
    log('pid zero-based poem; previous_seen -1 first, 1 most recent 聽 was followed by 見, 0 otherwise; wrote is not used to filter; raw probability effects, A=n97 B=n101 J=both')


def effects(d,mode,direction):
    def get(lab):
        if direction=='H':
            return (d[mode+'_R'+lab] + d[mode+'_K'+lab])/2
        return d[mode+'_'+direction+lab]
    return tuple(get(x) for x in 'ABJ')


class Shuffle:
    """Exact within-cell permutation expectation, allowing integer multiplicity.
    For A_i split B_j at -A_i; prefix sums give total weight and sum of B on
    the negative side, so sum_j w_j |A_i+B_j| needs no pairwise tensor.
    totals() returns the unnormalized sum over i, with its multiplicity w_i.
    """
    def __init__(self,a,b,cell):
        self.a,self.b=a,b
        self.order = t.empty_like(cell)
        self.start = t.empty_like(cell)
        self.cut = t.empty_like(cell)
        self.stop = t.empty_like(cell)
        cursor=0
        for c in t.unique(cell):
            ix = (cell==c).nonzero().flatten()
            ranks = ix[b[ix].argsort()]
            n=len(ix)
            self.order[cursor:cursor+n] = ranks
            self.start[ix] = cursor
            self.cut[ix] = cursor+t.searchsorted(b[ranks],-a[ix])
            self.stop[ix] = cursor+n
            cursor+=n
        assert cursor==len(a)
        self.sorted_b = b[self.order]
        self.both = a+b

    def totals(self,w):
        sw=w.index_select(1,self.order)
        prefix=F.pad(sw.cumsum(1),(1,0))
        pref_b=F.pad((sw*self.sorted_b).cumsum(1),(1,0))
        base=prefix.index_select(1,self.start)
        size=(prefix.index_select(1,self.stop)-base).clamp_min_(1.)
        less=prefix.index_select(1,self.cut)-base
        left=pref_b.index_select(1,self.cut)-pref_b.index_select(1,self.start)
        # sum_i w_i E_j[A_i+B_j] == sum_i w_i(A_i+B_i) even with empty cells.
        return w@self.both-2*(w*((less*self.a+left)/size)).sum(1)


def bin_id(d,nbin):
    return (d['full_C']*nbin).long().clamp_max(nbin-1)+(d['previous_seen']>=0).long()*nbin


def check_shuffle(d):
    a,b,_ = effects(d,'full','H')
    cells = bin_id(d,20)
    short = slice(0,173)
    x,y,c=a[short],b[short],cells[short]
    w = t.stack([t.ones_like(x),t.arange(len(x))%4,(c%3==1).double()])
    got = Shuffle(x,y,c).totals(w)
    brute=[]
    for z in w:
        coupled = (c[:,None]==c[None,:]).double()*z[None,:]
        val = ((x[:,None]+y[None,:]).abs()*coupled).sum(1)/coupled.sum(1).clamp_min(1.)
        brute.append(z@val)
    error = (t.stack(brute)-got).abs().max().item()
    assert error < 1e-9
    log(f'Exact shuffle check vs explicit cells including unequal multiplicities and empty strata: max error={error:.3e} PASS')
    x=a.abs()
    rev=t.empty_like(x)
    for k in t.unique(cells):
        ix=(cells==k).nonzero().flatten()
        order=ix[x[ix].argsort()]
        rev[order]=-x[order.flip(0)]
    for name,u,v in [('perfect',a,-a),('reversed',x,rev)]:
        g=(u.abs()+v.abs()).sum()
        actual=float((u+v).abs().sum()/g)
        null=float(Shuffle(u,v,cells).totals(t.ones_like(u)[None])[0]/g)
        log(f'Arithmetic controls, not model effects | {name}: a={actual:.6f} shuffle={null:.6f} gain={null-actual:+.6f}')
    for nb in (20,100):
        sizes=bin_id(d,nb).bincount(minlength=2*nb)
        log(f'Shuffle: P width {1/nb:.2f} x first/repeat, nonempty cells {int((sizes>0).sum())}/{len(sizes)} singleton sites {int((sizes==1).sum())} largest cell {int(sizes.max())}')


def groups(d):
    p=d['previous_seen']
    return dict(all=p>=-1,first=p<0,repeat=p>=0,yes=p==1,other=p==0)


def bootstrap(d):
    # All principal aggregates share exactly the same resampled poem counts.
    # Output index 0: empirical data; remaining entries: bootstrap replicates.
    masks=groups(d)
    feats={}
    def add(name,value,which=GROUPS):
        for g in which:
            feats[g+'/'+name] = value*masks[g]
    add('n',t.ones_like(d['full_C']))
    for j in (97,101):
        ac,ad=d[f'C_n{j}'],d[f'D_n{j}']
        add(f'da{j}',ac-ad)
        add(f'on{j}',(ac>0).double())
    add('act_both',((d['C_n97']>0)&(d['C_n101']>0)).double())
    plans={}
    match={'n':t.ones_like(d['full_C'])}
    for mode in MODES:
        for key in ('C','D'):
            add(mode+key,d[mode+'_'+key])
        for direction in DIRECTIONS:
            pref=mode+direction
            a,b,j=effects(d,mode,direction)
            gross=a.abs()+b.abs()
            for name,v in {'A':a,'B':b,'J':j,'G':gross,'L':j.abs(),'sumabs':(a+b).abs(),'interaction':(j-a-b).abs()}.items():
                add(pref+name,v)
            if mode in ['full','held']:
                plans[pref]=Shuffle(a,b,bin_id(d,20))
            if mode=='full':
                good=(a>EPS)&(b< -EPS)
                other=(a< -EPS)&(b>EPS)
                for name,v in {'expected':good,'oppose':good|other,'domA':(a.abs()>2*b.abs())&(a.abs()>EPS),
                               'domB':(b.abs()>2*a.abs())&(b.abs()>EPS),'half':(j.abs()<=gross*.5)&(gross>EPS),
                               'Jpos':j>EPS,'Jneg':j< -EPS}.items():
                    add(pref+name,v.double())
                add(pref+'absA',a.abs())
                add(pref+'absB',b.abs())
                if direction=='H':
                    plans[pref+'fine']=Shuffle(a,b,bin_id(d,100))
            if direction=='H':
                match[mode+'J']=j
                match[mode+'G']=gross
    # Overlap panel by previous outcome and fixed baseline probability bin.
    ix=masks['repeat'].nonzero().flatten()
    bin20=bin_id(d,20)[ix]-20
    cells=bin20+20*d['previous_seen'][ix]
    match={key:v[ix] for key,v in match.items()}
    matrix=t.stack(list(feats.values()),1)
    delmask=list(feats)
    del feats
    # Preaggregate linear totals at poem level. Zero-hit poems still drawn.
    bypoem=t.zeros(N,matrix.shape[1],dtype=DT).index_add_(0,d['pid'],matrix)
    del matrix
    gen=t.Generator().manual_seed(SEED)
    result=[]
    log(f'Whole-poem paired bootstrap {BOOT} draws, torch seed {SEED}, 95% percentile; all {N} poems incl. zero-hit, cell shuffle and overlap weights recomputed per draw')
    for step in range(0,BOOT,40):
        size=min(40,BOOT-step)
        pids=t.randint(N,(size,N),generator=gen)
        draws=t.zeros(size,N,dtype=DT).scatter_add_(1,pids,t.ones_like(pids,dtype=DT))
        if not step:
            draws=t.cat((t.ones((1,N),dtype=DT),draws))
        assert (draws.sum(1)==N).all()
        sums=dict(zip(delmask,(draws@bypoem).T))
        event=draws.index_select(1,d['pid'])
        for key,fun in plans.items():
            sums[key+'null']=fun.totals(event)
        rw=event.index_select(1,ix)
        strata={}
        for key,x in match.items():
            strata[key]=t.zeros(len(rw),40,dtype=DT).index_add_(1,cells,rw*x).view(len(rw),2,20)
        ns=strata['n']
        ov=ns[:,0]*ns[:,1]/ns.sum(1).clamp_min(1.)
        assert (ov.sum(1)>0).all()
        sums['overlap']=ov.sum(1)
        for key,v in strata.items():
            if key=='n':
                continue
            pair=(v/ns.clamp_min(1.)*ov[:,None,:]).sum(2)/ov.sum(1)[:,None]
            sums['stdother'+key],sums['stdyes'+key]=pair.T
        result.append(sums)
        if (step+size)%600==0:
            progress('poem bootstrap draws', step+size)
    z={key:t.cat([piece[key] for piece in result]) for key in result[0]}
    assert all(len(v)==BOOT+1 and t.isfinite(v).all() for v in z.values())
    assert int(z['all/n'][0])==len(d['pid'])
    for g in GROUPS:
        assert z[g+'/n'].min()>0
        for k in delmask:
            if k.startswith(g+'/') and k!=g+'/n':
                z[k]=z[k]/z[g+'/n']
    for key in plans:
        z[key+'null']/=z['all/n']
    return z


def bounds(v):
    assert t.isfinite(v).all()
    return v[1:].quantile(t.tensor([.025,.975],dtype=DT)).tolist()


def fmt(v,n=5,signed=False):
    spec=('+' if signed else '')+f'.{n}f'
    p,l,h=[format(x,spec) for x in (float(v[0]),*bounds(v))]
    return f'{p} [{l}, {h}]'


def point(v,n=5,signed=False):
    return format(float(v[0]),('+' if signed else '')+f'.{n}f')


def panel(z,mode,direction,g='all'):
    pref=g+'/'+mode
    c=z[pref+'C']
    d=z[pref+'D']
    a,b,j,gross,l,s,e=[z[pref+direction+key] for key in ('A','B','J','G','L','sumabs','interaction')]
    assert gross.min()>0
    out=dict(C=c,D=d,T=c-d,A=a,B=b,J=j,G=gross,L=l,r=l/gross,a=s/gross,e=e/gross,b=j/gross,addbal=(a+b)/gross)
    null=mode+direction+'null'
    if g=='all' and null in z:
        u=z[null]/gross
        out.update(u=u,da=u-out['a'],dr=u-out['r'],L0=z[null])
    return out


def main_result(z):
    log('\n=== Independent path effects: full trajectories ===')
    log('R restore from C on D; K cost of cutting on C; H within-event average. Signs measure help from n25. C intact and D n25 off.')
    log('A=n97 B=n101 J=joint. All pp are percentage points of sampled P(見); shares are percent of sender T. Percentile intervals paired by poem.')
    p=panel(z,'full','H')
    log('P(見) C',fmt(p['C'],6),'D',fmt(p['D'],6),'T pp',fmt(100*p['T'],5,True))
    log('Local metrics: G=mean(|A|+|B|), L=mean|J|, r=L/G, a=mean|A+B|/G, e=mean|J-A-B|/G, b=mean J/G; u=exact conditional shuffled additive retention.')
    log('Frequencies over ALL sites. expected=A>0>B; oppose also counts reverse; dom=over twice the other magnitude, winner nonzero; half=nonzero gross and |J|<=gross/2; dead band 1e-10.')
    ps=[]
    for direction in DIRECTIONS:
        pref='all/full'+direction
        p=panel(z,'full',direction)
        if direction!='H':
            ps.append(p)
        log('\n'+direction)
        for k in ['A','B','J']:
            log(f'{direction} {k} signed pp',fmt(100*p[k],5,True),' share % of T',fmt(100*p[k]/p['T'],3,True))
        for k in ['absA','absB']:
            log(direction,k,'pp',fmt(100*z[pref+k]))
        for k in ['G','L','L0']:
            log(direction,k,'pp',fmt(100*p[k]))
        log(direction,'additive mean absolute pp',fmt(100*z[pref+'sumabs']), 'mean absolute interaction pp',fmt(100*z[pref+'interaction']))
        for k in ['r','a','e','b','u','da','dr']:
            log(direction,k,fmt(p[k],5,k in ('da','dr','b')))
        log(direction,'cancelled %',fmt(100*(1-p['r']),2),'shuffled cancelled %',fmt(100*(1-p['u']),2))
        for k in ['expected','oppose','domA','domB','half','Jpos','Jneg']:
            log(direction,k,'%',fmt(100*z[pref+k],2))
        if direction=='H':
            fine=z['fullHfinenull']/p['G']
            log('H fine bins 0.01 | u',fmt(fine),'u-a',fmt(fine-p['a'],5,True),'u-r',fmt(fine-p['r'],5,True))
    signs=all(bounds(p['T'])[0]>0 and bounds(p['A'])[0]>0 and bounds(p['B'])[1]<0 for p in ps)
    wrong=any(bounds(p['A'])[1]<0 or bounds(p['B'])[0]>0 or bounds(p['T'])[1]<0 for p in ps)
    lost=all(max(bounds(p['r'])[1],bounds(p['a'])[1])<.50 for p in ps)
    left=all(bounds(p['r'])[0]>.50 for p in ps)
    verdict='SUPPORTED' if signs and lost else ('REFUTED' if wrong or left else 'MIXED/UNRESOLVED')
    plus=all(min(bounds(p['da'])[0],bounds(p['dr'])[0])>0 for p in ps)
    minus=all(max(bounds(p['da'])[1],bounds(p['dr'])[1])<0 for p in ps)
    how='excess same-prefix matching' if plus else ('excess separation' if minus else 'inconclusive/mixed')
    log(f'VERDICT: opposite signed routes replicated={signs}; majority local cancellation {verdict} (bar 0.50 on r and a, both directions); shuffle: {how}')
    log('Shuffle gap size: da=u-a, dr=u-r; small if |gap| <0.05 of gross at point estimate.',[(k,point(p[k]),abs(float(p[k][0]))<.05) for p in ps for k in ['da','dr']])


def details(d,z):
    log('\n=== History: yes if the last earlier 聽 took 見; other if it took anything else. ===')
    log('Counts of sites and unique poems (poems can span groups). Means: P(C), change of ReLU activation C-D, on fractions in C. No current follower selection.')
    for g,mask in groups(d).items():
        printed=' '.join(k+'='+point(z[g+'/'+k]) for k in ['fullC','da97','da101','on97','on101','act_both'])
        log(g,'sites',int(mask.sum()),'poems',len(t.unique(d['pid'][mask])),printed)
        log('  H site percentages', ' '.join(k+'='+point(100*z[g+'/fullH'+k],2) for k in ['expected','oppose','domA','domB','half','Jpos','Jneg']))
    log('Overlap check (fixed baseline 0.05 bins): yes / other counts by bin, left endpoint inclusive.')
    ids=bin_id(d,20)-20
    counts=t.zeros((2,20),dtype=t.long)
    for i in range(20):
        for k in range(2):
            counts[k,i]=((ids==i)&(d['previous_seen']==k)).sum()
        log(f'{i/20:.2f}: {int(counts[1,i])} / {int(counts[0,i])}')
    both=(counts.min(0).values>0)
    ov=counts[0].double()*counts[1]/counts.sum(0).clamp_min(1)
    assert abs(float(ov.sum()-z['overlap'][0]))<1e-8
    log('Common bins',int(both.sum()),'of 20; sites in common bins yes / other',int(counts[1,both].sum()),int(counts[0,both].sum()),'overlap weight sum',fmt(z['overlap'],2))
    log('Standardized weights w_h=n_yes*n_other/n, effective sites by Kish (not effective poems): yes, other',*[f'{float(ov.sum().square()/(ov.square()/counts[k].clamp_min(1)).sum()):.1f}' for k in [1,0]])
    log('full: receiver across prefix. held: earlier keys at host. locked: earlier keys at C even on D. off: vocabulary-only readout, same text.')
    deltas={}
    stds={}
    for mode in MODES:
        log('\n--',mode,'--')
        for direction in DIRECTIONS:
            px={g:panel(z,mode,direction,g) for g in GROUPS}
            p=px['all']
            if mode=='held':
                log(mode,direction,'r',fmt(p['r']),'a',fmt(p['a']),'u',fmt(p['u']),'u-a',fmt(p['da'],5,True),'u-r',fmt(p['dr'],5,True))
            if direction=='H':
                log('H group table: signed A B J then G and L in pp; r,a,b and additive balance (last two signed) are ratios to gross')
                for g,v in px.items():
                    log(mode,direction,g,' '.join(k+'='+point(v[k]*100,5,k in ('A','B','J')) for k in ['A','B','J','G','L']),
                        'r='+fmt(v['r']),'a='+point(v['a']),'b='+fmt(v['b'],5,True),'addbal='+point(v['addbal'],5,True))
            yes,no=px['yes'],px['other']
            delta=yes['b']-no['b']
            deltas[mode+direction]=delta
            log(mode,direction,'yes-other b',fmt(delta,5,True),'delta J pp',fmt(100*(yes['J']-no['J']),5,True),'delta additive balance',fmt(yes['addbal']-no['addbal'],5,True))
        std={g:z['std'+g+mode+'J']/z['std'+g+mode+'G'] for g in ('yes','other')}
        stds[mode]=std['yes']-std['other']
        log(mode,'H overlap-standardized b yes',fmt(std['yes'],5,True),'other',fmt(std['other'],5,True),'delta',fmt(stds[mode],5,True))
        x=deltas[mode+'H']
        track=(bounds(x)[0]>0 or bounds(x)[1]<0) and all(float(x[0]*deltas[mode+q][0])>0 for q in ('R','K'))
        log(mode,'tracking',track,'appreciable at |delta|>=0.05',abs(float(x[0]))>=.05)
    full=deltas['fullH']
    for mode in ['held','locked','off']:
        change=full-deltas[mode+'H']
        smaller=abs(float(full[0]))>abs(float(deltas[mode+'H'][0]))
        attenuation=smaller and (bounds(change)[0]>0 if float(full[0])>0 else bounds(change)[1]<0)
        log('H full minus',mode,'change in delta b',fmt(change,6,True),'attenuation by rule',attenuation,'standardized change',fmt(stds['full']-stds[mode],6,True))
    log('No contrast above edits the text; copy controls change the current prediction only.')


def main():
    global m,W,TING,JIAN
    log('D127 | 聽→見 | L0 n25 → L1 n97 and n101, independently tested after D79')
    log('Run',RUN.name,'analyze.py sha256',sha(RUN/'analyze.py'))
    pins('start')
    try:
        t.set_num_interop_threads(1)
        m=load(threads=1)
    except Exception as exc:
        log('blocked: model load',repr(exc))
        raise
    W=m.W
    TING,JIAN=m.id['聽'],m.id['見']
    assert (m.c['width'],m.c['layers'],m.c['heads'],m.c['vocab'],m.id['＊'])==(128,2,2,384,1)
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==DT
    log('torch',t.__version__,m.embed.device,DT,'threads',t.get_num_threads(),'nice',os.nice(0),'ids 聽 見',TING,JIAN)
    log('Metric: 384 vocabulary items plus pointer, merged by id; ＊ blocked then T=0.85. Two 128-wide layers; activation substitutions in memory.')
    calibrate(measure('calibration'))
    d=measure('independent')
    save_events(d)
    check_shuffle(d)
    progress('independent patches saved; starting bootstrap')
    z=bootstrap(d)
    main_result(z)
    details(d,z)
    (RUN/'poem.txt').write_text(poem(m,20261227)+'\n',encoding='utf8')
    log('Stock ritual seed 20261227, outside analysis, poem.txt sha256',sha(RUN/'poem.txt'))
    pins('end')
    log('Weight and registration pins unchanged | GATES PASS | D127 COMPLETE')
    progress('done')


if __name__=='__main__':
    with (RUN/'output.txt').open('w',encoding='utf8',buffering=1) as report, t.inference_mode():
        try:
            main()
        except Exception:
            log('BLOCKED',traceback.format_exc())
            raise
