"""D135. Run with campaign dpy analyze.py, cwd this run folder.

Only stock forward() computes hidden states. Read the pointer inputs with a tap,
edit two scores in a copy of the final row, renormalize, keep the original ids.
All comparisons are between two SLOTS, never between merged word probabilities.
"""
import sys
sys.dont_write_bytecode = True
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import gzip, hashlib, io, json, math, os, random, time
import torch as T

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR
from daughter import rms_norm

WPATH = Path(WDIR) / 'model.safetensors'
REG = HERE / 'PREREG.md'
FIX = HERE.parent / '20261225-burn-D73' / 'confirm-stock.txt'
HOLD = HERE.parent / '20261225-burn-D77' / 'pages.jsonl.gz'
DIGESTS = {WPATH: '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
           REG: 'd8896e931de42340d63c530ab80371f9f900ae5c568aa9790525085d548664f3',
           FIX: '298ec4d56a43a87b02d381439ed5df08806a5f0eaae49d0f26de9d836a668ea7',
           HOLD: 'd67f9ca3477ea9e719fdc9d0deb4d82d7556dbec20e192eedf181ad99125722c'}
S0, S1 = 730259000, 7700000
N0, N1 = 1536, 2048
R, B = 999, 2000
CROSS = [(40,12), (40,4), (24,12), (24,4)]
FT = T.float64
T.set_default_dtype(FT)
EPS = 1e-9
ERROR = defaultdict(float)
CHECKS = Counter()

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def hashcheck(stage):
    for path, expected in DIGESTS.items():
        h = sha(path)
        print(stage, path.parent.name+'/'+path.name, 'sha256', h)
        assert h == expected, path.name

def close(key, x, y=0.):
    d = (x-y).abs().max().item()
    ERROR[key] = max(ERROR[key],d)
    assert math.isfinite(d) and d <= EPS, (key, d)

def show(s):
    return s.replace('\n','⏎').replace(' ','␠')

def han(c):
    return '\u4e00' <= c <= '\u9fff'

def archive(m, held):
    if held:
        data = {}
        with gzip.open(HOLD, 'rt', encoding='utf8') as f:
            for line in f:
                rec = json.loads(line)
                if rec['arm'] != 'stock':
                    break  # all stock rows are first
                assert rec['seed'] == S1+len(data)
                data[rec['seed']] = rec['text']
        assert len(data) == N1
    else:
        data = {S0+i:s.replace('⏎','\n').replace('␠',' ') for i,s in enumerate(FIX.read_text().splitlines())}
        assert len(data) == N0
    for i,(seed,s) in enumerate(data.items()):
        ids = m.encode(s)
        assert len(ids) == 81 and s.startswith('~') and 1 not in ids and s == m.decode(ids)
        if i < 4:
            assert m.generate('~',80,temperature=0.85,seed=seed) == s, seed
    print('D77 natural' if held else 'D73 source', 'seeds',min(data),'to',max(data),'poems',len(data),
          'bare ~ plus 80 temperature 0.85 replay against stock generate 4/4 PASS')
    return data

@dataclass(frozen=True)
class Trial:
    seed: int
    kind: str
    t: int
    j: int
    k: int
    text: str  # visible prefix only

    @property
    def lag(self):
        return self.t-self.j, self.t-self.k

    @property
    def triple(self):
        return self.text[-1], self.text[self.j], self.text[self.k]

    @property
    def unordered(self):
        a,x,y = self.triple
        return (a,*sorted((x,y)))

    def check(self):
        a,x,y = self.triple
        assert len(self.text) == self.t+1 and self.text[0] == '~'
        assert 0 < self.j < self.k < self.t and a != x and a != y
        assert [i+1 for i,c in enumerate(self.text[:-1]) if c == a] == [self.j,self.k]
        assert (x==y) == (self.kind in ('XX','YY'))
        if self.kind in ('N1','F+','F-','Q+','Q-'):
            assert self.text.count(x)==self.text.count(y)==1 and all(map(han,self.triple))

@dataclass(frozen=True)
class Row:
    u: Trial
    vo: float
    vn: float
    bias: float
    co: float
    cn: float
    do: float
    dn: float
    po: float
    pn: float
    raw: float
    sc: float
    sd: float

    @property
    def c(self): return self.co-self.cn
    @property
    def d(self): return self.do-self.dn
    @property
    def p(self): return self.po-self.pn
    @property
    def v(self): return self.vo-self.vn

# Build each prompt without using a model score. A batch item can carry several
# natural third-occurrence trials; the stock triangular mask hides the suffix.
def fixed_pages(m, data):
    counts = Counter()
    for seed,s in data.items():
        ids = m.encode(s)
        successors = defaultdict(set)
        for a,x in zip(ids,ids[1:]):
            if a != x and han(m.vocab[a]) and han(m.vocab[x]):
                successors[a].add(x)
        options = sorted(i for i,values in successors.items() if len(values)>=2)
        if not options:
            counts['no_triple'] += 1
            continue
        r = random.Random(1350000 + seed-S0)
        a = r.choice(options)
        x,y = r.sample(sorted(successors[a]),2)
        fill = [w for w in ids if w not in (a,x,y)][:44]
        if len(fill)<44:
            counts['short'] += 1
            continue
        counts['sources'] += 1
        t = 48
        def make(kind, j, k, old, new):
            it = iter(fill)
            targets = {j-1:a, j:old, k-1:a, k:new, t:a}
            z = [targets[i] if i in targets else next(it) for i in range(t+1)]
            assert not list(it) and z[0]==0 and z.count(a)==3
            return Trial(seed,kind,t,j,k,m.decode(z))
        for far,near in CROSS:
            j,k = t-far, t-near
            pos = make('F+',j,k,x,y)
            neg = make('F-',j,k,y,x)
            assert Counter(pos.text)==Counter(neg.text)
            assert [i for i in range(t+1) if pos.text[i]!=neg.text[i]] == [j,k]
            for u in (pos,neg):
                yield u.text,[u]
                if (far,near)==CROSS[0] and u.text[t-2]!=u.text[t-1]:
                    v = u.text[:t-2]+u.text[t-1]+u.text[t-2]+u.text[-1]
                    assert Counter(v)==Counter(u.text) and v[:k+1]==u.text[:k+1]
                    w = Trial(seed,'Q'+u.kind[-1],t,j,k,v)
                    yield v,[w]
        for kind,word in [('XX',x),('YY',y)]:
            w = make(kind,t-40,t-12,word,word)
            assert w.text.count(m.vocab[word])==2
            yield w.text,[w]
    assert sum(counts.values()) == N0
    print('fixed filtering: sources',counts['sources'],'no_triple',counts['no_triple'],'short',counts['short'])

def natural_pages(data):
    n = Counter()
    for seed,text in data.items():
        seen = defaultdict(list)
        us = []
        for t,a in enumerate(text[:80]):
            if len(seen[a])==2:
                n['third']+=1
                j,k = [u+1 for u in seen[a]]
                x,y = text[j],text[k]
                s = text[:t+1]
                if a in (x,y):
                    n['self']+=1
                elif x==y:
                    n['same']+=1
                else:
                    if not all(map(han,[a,x,y])):
                        kind='NS'
                    elif s.count(x)==s.count(y)==1:
                        kind='N1'
                    else:
                        kind='NH'
                    n[kind]+=1
                    us.append(Trial(seed,kind,t,j,k,s))
            seen[a].append(t)
        if us:
            yield text[:80],us
    assert n['third']==sum(n[k] for k in ('self','same','NS','NH','N1'))
    print('natural filtering t=0..79:',dict(n),'self first (follower=A), then same; NS non-Han triple; NH extra follower tokens; N1 singleton Han')

def gap(z):
    return z[:,0]-z[:,1]

def direct_checks(m, trials, input_ids, cols, t, c, d, plog, v, joint, edits):
    """Prefix-only check of stock patch at source API, distinct from row surgery."""
    for i,u in enumerate(trials):
        if CHECKS['direct.'+u.kind] >= 3:
            continue
        token = input_ids[i:i+1,:u.t+1].clone()
        assert m.decode(token[0].tolist())==u.text
        for arm,part in (('stock',None),('off',None),('swapC',c),('swapD',d)):
            alt = copy(m)
            def hooked(x,name,index):
                base = m._scores(x,name,index)
                if name=='pointer':
                    if arm=='off':
                        base.fill_(-math.inf)
                    elif part is not None:
                        diff = (part[i,1]-part[i,0]).item()
                        base[0,-1,u.j] += diff
                        base[0,-1,u.k] -= diff
                return base
            alt._scores = hooked
            cache={}
            lp = alt.forward(token,cache)[0,-1]
            if arm=='off':
                close('stock_off_logP',lp,v[i])
            elif arm=='stock':
                close('prefix_only_P',lp.exp(),plog[i].exp())
                close('prefix_only_copy',cache['copy'][0,-1],joint[i,384:384+u.t+1])
            else:
                route,merged = edits[arm]
                close('direct_'+arm+'_copy',cache['copy'][0,-1],route[i,:u.t+1])
                close('direct_'+arm+'_merged',lp.exp(),merged[i])
        CHECKS['direct.'+u.kind] += 1

def score(m,pages):
    tapped = copy(m)
    buf={}
    def tap(x,name,index):
        result = m._scores(x,name,index)
        if name=='pointer':
            buf['h'],buf['s'] = x,result
        return result
    tapped._scores = tap
    result=[]
    previous=None
    wk,wq = m.W['pointer.k'].T,m.W['pointer.q'].T
    hh = m.c['width']//2
    root = math.sqrt(m.c['width'])
    assert hh==64 and m.c['vocab']==384
    def one_batch(batch):
        nonlocal previous
        trials = [u for _,row in batch for u in row]
        for u in trials: u.check()
        bi = T.tensor([i for i,(_,row) in enumerate(batch) for _ in row])
        t = T.tensor([u.t for u in trials])
        cols = T.tensor([(u.j,u.k) for u in trials])
        ids = T.tensor([m.encode(page) for page,_ in batch])
        cache={}
        logp = tapped.forward(ids,cache)[bi,t]
        h,full = buf.pop('h'),buf.pop('s')[bi,t]
        visible_ids = ids[bi]
        keep = visible_ids.clone()
        paid = visible_ids.gather(1,cols)
        logged = cache['copy'][bi,t]
        CHECKS['forward_batches'] += 1
        CHECKS['scored'] += len(trials)
        assert T.isneginf(full[T.arange(full.shape[1])[None,:]>t[:,None]]).all()
        # Only the two candidate positions need decomposition. Positions of A
        # are exactly cols-1. Use two unshifted gathers to expose both keys.
        z = h[bi,t]
        q = z @ wq
        before = (h[bi[:,None],cols-1] @ wk)[:,:,:hh]
        now = (h[bi[:,None],cols] @ wk)[:,:,hh:]
        ck = T.cat((before,now),-1)
        d = (before * q[:,None,:hh]).sum(2)/root
        c = (now * q[:,None,hh:]).sum(2)/root
        p = m.W['position.2'][t[:,None],cols]
        close('two_scores',c+d+p,full.gather(1,cols))
        vb = m.W['bias'][t]
        logits = z @ m.unembed.T + vb
        v = logits.log_softmax(1)
        vx = v.gather(1,paid)
        bias = gap(vb.gather(1,paid))
        raw = gap(logged.gather(1,cols).log())
        close('cache_logodds',raw,gap(c)+gap(d)+gap(p))
        joint = T.cat([logits,full],1).softmax(1)
        close('stock_joint_copy',joint[:,384:],logged)
        close('stock_merge',joint[:,:384].scatter_add(1,visible_ids,joint[:,384:]),logp.exp())
        same = paid[:,0]==paid[:,1]
        if same.any():
            close('same_V',gap(vx)[same])
            # Give both A's and both same followers their respective bare keys.
            bare = rms_norm(m.embed[visible_ids[same]]) @ wk
            ii = T.arange(len(bare))[:,None]
            kb = T.cat((bare[ii,cols[same]-1,:hh],bare[ii,cols[same],hh:]),2)
            close('bare_identical_key',kb[:,0],kb[:,1])
            close('bare_C',gap((kb[:,:,hh:]*q[same,None,hh:]).sum(2)/root))
            close('bare_D',gap((kb[:,:,:hh]*q[same,None,:hh]).sum(2)/root))
        def same_id_check(probs):
            if same.any():
                pair = probs[same].gather(1,cols[same])
                pair = pair/pair.sum(1,keepdim=True)
                pooled = T.zeros_like(logits[same]).scatter_add(1,paid[same],pair)
                close('same_id_conditional_mass',pooled.gather(1,paid[same,:1]),1.)
                CHECKS['same_ID_per_arm'] += int(same.sum())
        same_id_check(logged)
        edits,swaps={},[]
        for arm,part in [('swapC',c),('swapD',d)]:
            delta = part.flip(1)-part
            changed = full.clone().scatter_add_(1,cols,delta)
            rest = T.ones_like(full,dtype=T.bool).scatter_(1,cols,False)
            assert T.equal(changed[rest],full[rest])
            dist = T.cat([logits,changed],1).softmax(1)
            route = dist[:,384:]
            merged = dist[:,:384].scatter_add(1,visible_ids,route)
            close(arm+'_mass',merged.sum(1),1.)
            new = gap(route.gather(1,cols).log())
            close(arm+'_delta',new-raw,-2*gap(part))
            same_id_check(route)
            edits[arm]=(route,merged)
            swaps.append(new)
        assert T.equal(visible_ids,keep) and T.equal(visible_ids.gather(1,cols),paid)
        direct_checks(m,trials,visible_ids,cols,t,c,d,logp,v,joint,edits)
        entries = T.cat([vx,bias[:,None],c,d,p,raw[:,None],swaps[0][:,None],swaps[1][:,None]],1)
        assert T.isfinite(entries).all()
        for i,(u,vals) in enumerate(zip(trials,entries.tolist())):
            if u.kind.startswith('Q'):
                last_u,last_keys = previous
                assert last_u.kind=='F'+u.kind[1] and u.seed==last_u.seed and u.lag==last_u.lag
                close('query_only_keys',ck[i],last_keys)
                CHECKS['Q_key_pairs']+=1
            if u.kind.startswith('F') and u.lag==CROSS[0]:
                previous=(u,ck[i].clone())
            result.append(Row(u,*vals))
    block=[]
    for item in pages:
        block.append(item)
        if len(block)==32:
            one_batch(block)
            block=[]
    if block: one_batch(block)
    return result

def ledger(path,rows):
    # These columns suffice to recompute all contrasts; underscores o,n denote
    # the older and newer slot. Newlines and spaces encoded with visible glyphs.
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as gz:
        with io.TextIOWrapper(gz,encoding='utf8') as f:
            print('seed kind t j k A Xold Ynew logPv_o logPv_n bias_diff C_o C_n D_o D_n P_o P_n logCopyOdds swapC_logOdds swapD_logOdds prefix'.replace(' ','\t'),file=f)
            for w in rows:
                u=w.u
                print(u.seed,u.kind,u.t,u.j,u.k,*map(show,u.triple),w.vo,w.vn,w.bias,w.co,w.cn,w.do,w.dn,w.po,w.pn,w.raw,w.sc,w.sd,show(u.text),sep='\t',file=f)
    print('receipt',path.name,'rows',len(rows),'sha256',sha(path))

# Statistics in older-minus-newer orientation. Edited log odds are measured
# after re-softmax; -P takes out only the final pointer distance offset.
def arrays(rows):
    return T.tensor([[w.c,w.d,w.v,w.p,w.bias,w.raw,w.sc,w.sd] for w in rows])

def agree(a,b): return (1+a.sign()*b.sign())/2

def flip(a,b): return 1-agree(a,b)

def metrics(arr):
    c,d,v,p,b,raw,sc,sd = arr.unbind(1)
    s = v.sign()
    both = c+d
    ac,ad = s*c,s*d
    agreeC,agreeD = agree(c,v),agree(d,v)
    rc,rd = flip(both,sc-p),flip(both,sd-p)
    close('swap_decider',rc,0.5*(1+(c.abs()-d.abs()).sign()))
    close('flips_complementary',rc+rd,1.)
    return dict(AC=ac,AD=ad,leadC=ac-ad,AL=s*both,AP=s*p,Araw=s*raw,
                hitC=agreeC,hitD=agreeD,hitL=agree(both,v),hitRaw=agree(raw,v),
                absC=c.abs(),absD=d.abs(),absL=both.abs(),absP=p.abs(),absV=v.abs(),
                flipC=rc,flipD=rd,rawFlipC=flip(raw,sc),rawFlipD=flip(raw,sd),
                ASwapC=s*(sc-p),ASwapD=s*(sd-p),
                rawASwapC=s*sc,rawASwapD=s*sd,
                favL=(s*both).sigmoid(),favSwapC=(s*(sc-p)).sigmoid(),favSwapD=(s*(sd-p)).sigmoid(),
                favRaw=(s*raw).sigmoid(),favRawSwapC=(s*sc).sigmoid(),favRawSwapD=(s*sd).sigmoid(),
                biasHit=agree(b,v),biasC=agree(b,c),biasD=agree(b,d),
                olderV=(1+s)/2,olderC=(1+c.sign())/2,olderD=(1+d.sign())/2,
                olderL=(1+both.sign())/2,olderRaw=(1+raw.sign())/2,
                posChanges=flip(both,raw),oppose=(c*d<0).to(FT))

def bootstrap(keys,cols,seed):
    # Count Poisson-free multinomial bootstrap multiplicities by cluster;
    # divide by the actual resampled number of rows for ratio estimates.
    _,ix = T.unique(T.tensor(keys),return_inverse=True)
    n = int(ix.max())+1
    x = T.stack([*cols.values(),T.ones(len(keys))],1)
    per = T.zeros(n,x.size(1)).index_add_(0,ix,x)
    obs = per.sum(0)
    rng = T.Generator().manual_seed(seed)
    samples=[]
    for start in range(0,B,100):
        count = min(100,B-start)
        ids = T.randint(n,(count,n),generator=rng)
        mult = T.zeros(count,n).scatter_add_(1,ids,T.ones(count,n))
        sums = mult @ per
        samples.append(sums[:,:-1]/sums[:,-1:])
    ci=T.cat(samples).quantile(T.tensor([.025,.975]),dim=0)
    mu=obs[:-1]/obs[-1]
    close('cluster_means',mu,x[:,:-1].mean(0))
    return {label:tuple([mu[i].item(),ci[0,i].item(),ci[1,i].item()]) for i,label in enumerate(cols)}

def qstr(vals): return '%.5f [%.5f, %.5f]' % vals

def mini(label,a):
    if len(a)==0:
        print(label,'empty');return
    x=metrics(a)
    print(label,'n',len(a),*(f'{k}={x[k].mean():.5f}' for k in
        ('AC','AD','hitC','hitD','hitL','hitRaw','absC','absD','flipC','rawFlipC','rawFlipD','favL')))

def null_test(a,rows,held):
    seed = 1352702 if held else 1352701
    g=T.Generator().manual_seed(seed)
    cd,sign = a[:,:2],a[:,2].sign()
    assert (sign!=0).all()
    if not held:
        n=len(rows)//8
        assert 8*n==len(rows)
        order=[(geom,k) for geom in CROSS for k in ('F+','F-')]
        for z in range(n):
            group = rows[8*z:8*z+8]
            assert len({r.u.seed for r in group})==1 and [(r.u.lag,r.u.kind) for r in group]==order
        blocks=cd.reshape(n,8,2)
        def shuffle(): return blocks[T.randperm(n,generator=g)].reshape(-1,2)
    else:
        def bucket(k): return int(k>4)+int(k>12)+int(k>24)
        bins=defaultdict(list)
        for i,w in enumerate(rows):
            bins[tuple(map(bucket,w.u.lag))].append(i)
        units = [T.tensor(v) for v in bins.values()]
        print('lag stratum sizes',[(k,len(v)) for k,v in sorted(bins.items())])
        def shuffle():
            indices=T.empty(len(rows),dtype=T.long)
            for ix in units:
                indices[ix]=ix[T.randperm(len(ix),generator=g)]
            return cd[indices]
    obs=(cd*sign[:,None]).mean(0)
    null,plant=[],[]
    for i in range(R):
        u=shuffle()
        if i==0:
            close('permuted_marginals',u.sort(0).values,cd.sort(0).values)
        null.append((u*sign[:,None]).mean(0))
        planted=u+sign[:,None]*.20
        plant.append((planted*sign[:,None]).mean(0))
    null,plant = T.stack(null),T.stack(plant)
    close('plant_recovery',plant-null,.20)
    qs=null.quantile(T.tensor([.025,.975]),dim=0)
    print('score permutation seed',seed,'shuffles',R,'shuffled plus 0.20 nat oriented spike (pipeline diagnostic, not model data)')
    for i,tag in enumerate(['C','D']):
        print(f'{tag} observed={obs[i]:.5f} shuffle mean={null[:,i].mean():.5f} central95=[{qs[0,i]:.5f}, {qs[1,i]:.5f}]',
              f'ge_observed={int((null[:,i]>=obs[i]).sum())}/{R}',
              f'planted_above_sham_high={int((plant[:,i]>qs[1,i]).sum())}/{R}')
    return qs[1]

def primary(label,rows,held):
    a=arrays(rows)
    keys=[w.u.seed for w in rows]
    print('\nPRIMARY',label,'n',len(rows),'source clusters',len(set(keys)),
          'unique cues',len({w.u.triple[0] for w in rows}),'unordered triples',len({w.u.unordered for w in rows}))
    if len(set(keys))<400: print('FLAG reduced precision: below 400 clusters')
    c,d,v,p,b,raw,sc,sd=a.unbind(1)
    print('ties C D V L raw |C|−|D|',*[int((z==0).sum()) for z in (c,d,v,c+d,raw,c.abs()-d.abs())])
    cols = metrics(a)
    stats = bootstrap(keys,cols,1352802 if held else 1352801)
    for k,z in stats.items(): print(label,k,qstr(z))
    rivalry=(c*d<0)
    if rivalry.any():
        print(label,'C vs D conflict',int(rivalry.sum()),'C wins',int((c[rivalry].abs()>d[rivalry].abs()).sum()),
              'share %.5f'%cols['flipC'][rivalry].mean().item())
    print(label,'hits C D L raw',*[int((cols[k]==1).sum()) for k in ('hitC','hitD','hitL','hitRaw')],
          'reversals C D C_raw D_raw',*[int((cols[k]==1).sum()) for k in ('flipC','flipD','rawFlipC','rawFlipD')])
    mini(label+' V opposes census bias',a[v*b<0])
    mini(label+' V agrees with census bias',a[v*b>0])
    mini(label+' V favors old',a[v>0]);mini(label+' V favors new',a[v<0])
    hi=null_test(a,rows,held)
    guide='none';decider='none'
    for i,k in enumerate(('C','D')):
        x=stats['A'+k]
        lead=stats['leadC'][1] if i==0 else -stats['leadC'][2]
        parts=[x[0]>=.10,x[0]>hi[i].item(),x[1]>0,lead>0,stats['hit'+k][1]>.5]
        print(label,k,'guide bars mean>=0.10 beats_sham positive_low positive_lead_low hit_low>0.50',parts)
        if all(parts): guide=k
        if stats['flip'+k][1]>.5: decider=k
    print(label,'guide',guide,'decider',decider)
    return guide,decider

def fixed_diagnostics(f,rows):
    print('\nSECONDARY fixed: crossed geometry and order')
    for geom in CROSS:
        aa=arrays([r for r in f if r.u.lag==geom])
        mini('far/near '+str(geom),aa)
        print(' mean P %.5f mean older L %.5f mean older raw %.5f'%(aa[:,3].mean(),(aa[:,0]+aa[:,1]).mean(),aa[:,5].mean()))
    arr=arrays(f)
    half=(arr[::2]-arr[1::2])/2
    close('paired_position_cancels',half[:,3])
    mini('order-antisymmetric',half)
    print('paired P maxabs %.5f; V favorite changed identity across order %.5f'%(half[:,3].abs().max(),(arr[::2,2]*arr[1::2,2]>0).to(FT).mean()))
    mask=(arr[::2,2]*arr[1::2,2]<0)
    mini('paired V stable across order',half[mask])
    print('\nSAME CONTINUATION at far/near 40/12: lexical choice null; actual slot gaps can be nonzero')
    for name,sel in [('XY/YX',[r for r in f if r.u.lag==CROSS[0]]),('XX/YY',[r for r in rows if r.u.kind in ('XX','YY')])]:
        a=arrays(sel);x=metrics(a)
        print(name,'n',len(a),'mean_absV %.5f'%x['absV'].mean(),*(f'{k}={x[k].mean():.5f}' for k in ('absC','absD','absL','flipC','flipD','rawFlipC','rawFlipD')))
    print('shared copied-id mass conditional on these two slots: 1.00000 stock, C swap, D swap; max errors in gates below')
    print('\nQUERY-ONLY suffix exchange at far/near 40/12')
    idx={(w.u.seed,w.u.kind[-1]):w for w in f if w.u.lag==CROSS[0]}
    q=[r for r in rows if r.u.kind.startswith('Q')]
    base=[idx[r.u.seed,r.u.kind[-1]] for r in q]
    a=arrays(q)-arrays(base)
    close('suffix_fixed_prior',a[:,3:5])
    qkeys=[r.u.seed for r in q]
    print('changed suffix rows',len(q),'clusters',len(set(qkeys)),'skipped same suffix rows',len(idx)-len(q))
    vals=metrics(a)
    sub={k:vals[k] for k in ('absV','absC','absD','AC','AD','leadC','hitC','hitD','hitL','flipC')}
    sub['V_reverse'] = flip(arrays(q)[:,2],arrays(base)[:,2])
    for k,z in bootstrap(qkeys,sub,1352811).items(): print('query_delta',k,qstr(z))

def exemplar(accepted):
    # First of each class in seed, t order; no optimization on effect size.
    print('\nNATURAL EXAMPLES (first opposing halves by outcome; not prevalence samples)')
    seen=set()
    for r in accepted:
        if r.c*r.d>=0: continue
        win='C' if abs(r.c)>abs(r.d) else 'D'
        matches=(r.c+r.d)*r.v>0
        if (win,matches) in seen: continue
        seen.add((win,matches))
        u=r.u
        print('natural',u.seed,'t',u.t,'old',u.j,'new',u.k,'A X Y',*u.triple,show(u.text),'winner',win,'vocab_agrees',matches)
        print(f'  old/new V={r.v:.5f} C={r.c:.5f} D={r.d:.5f} P={r.p:.5f} L={r.c+r.d:.5f} raw={r.raw:.5f} rawSwapC={r.sc:.5f} rawSwapD={r.sd:.5f}')
        if len(seen)==4: break

def main():
    start = time.monotonic()
    print('D135 | EIM-1 | delayed/current 64/64 score test; prior D87-v; D09-repl-v | 2026-12-27')
    print('analyze.py sha256',sha(__file__))
    hashcheck('start')
    try:
        m=load(threads=1)
    except Exception as e:
        print('blocked:',str(e));raise
    print('cpu float64 torch',T.__version__,'threads',T.get_num_threads(),'nice',os.nice(0))
    assert m.embed.device.type=='cpu' and m.embed.dtype==FT and T.get_num_threads()==1
    print('No change to stock parameters; paired 95% percentile bootstrap with',B,'draws, resampling contributing source poems')
    print('fair coin rough 95% half-width',*[f'n={i}: {1.96*math.sqrt(.25/i):.5f}' for i in (400,1000)])
    print('j,k=older,newer; C=current gap, D=delayed gap, P=position.2 gap, L=C+D, raw=L+P; log odds in nats')
    print('V=pointer-off vocabulary log odds. A=mean after orienting to V favorite, hit=sign agreement, flip=swap reversal, fav=mean conditional probability given either slot. No temperature applied in scoring.')
    print('All subscripts by slot not token. A raw swap keeps position and both ids. Other swaps remove P for measurement. Bars apply only to PRIMARY rows.')
    print('\nFIXED t=48 lag pairs',CROSS,'both orders per source; filtering to 44 background tokens; F=distinct Q=swapped suffix; +XY -YX')
    inputs = archive(m,False)
    built = score(m,fixed_pages(m,inputs))
    print('rows by type',dict(Counter(w.u.kind for w in built)))
    ledger(HERE/'fixed.tsv.gz',built)
    f=[w for w in built if w.u.kind.startswith('F')]
    assert len(f)==8*len({w.u.seed for w in f})
    fixed = primary('fixed',f,False)
    fixed_diagnostics(f,built)
    print('\nHELD OUT, prompts not altered')
    test = archive(m,True)
    assert not set(inputs).intersection(test)
    print('shared full source poems',len(set(inputs.values()).intersection(test.values())))
    natural = score(m,natural_pages(test))
    ledger(HERE/'natural.tsv.gz',natural)
    accepted=[w for w in natural if w.u.kind=='N1']
    hold = primary('natural',accepted,True)
    print('\nSECONDARY natural sensitivity cuts')
    mini('all distinct Han incl extra tokens',arrays([w for w in natural if w.u.kind!='NS']))
    mini('extra tokens only Han',arrays([w for w in natural if w.u.kind=='NH']))
    mini('non-Han triple (at least one non-Han)',arrays([w for w in natural if w.u.kind=='NS']))
    mini('all distinct incl non-Han',arrays(natural))
    seen={w.u.unordered for w in f}
    mini('singleton Han unordered triple absent from fixed challenges',arrays([w for w in accepted if w.u.unordered not in seen]))
    exemplar(accepted)
    print('\nGATES absolute tolerance',EPS,'(⏎ newline, ␠ space)')
    print('counts',dict(CHECKS))
    assert CHECKS['scored']==len(natural)+len(built)
    assert CHECKS['same_ID_per_arm']==3*sum(w.u.kind in ('XX','YY') for w in built)
    assert CHECKS['Q_key_pairs']==sum(w.u.kind.startswith('Q') for w in built)
    for k,d in sorted(ERROR.items()): print('max_abs',k,'%.9g'%d)
    print('all numerical gates PASS; same IDs before/after, noncandidate scores unchanged')
    transfer = [a if a==b else 'none' for a,b in zip(fixed,hold)]
    passed=transfer.count('C')
    outcome=['REFUTED','PARTIALLY SUPPORTED','SUPPORTED'][passed]
    ritual=m.generate('~',80,temperature=.85,seed=20261227)
    assert len(ritual)==81 and 1 not in m.encode(ritual)
    (HERE/'poem.txt').write_text(ritual,encoding='utf8')
    print('poem.txt stock ritual seed 20261227',sha(HERE/'poem.txt'))
    hashcheck('end')
    print('D135 transferred: vocabulary guide',transfer[0],'more frequent decider',transfer[1])
    print('D135',outcome,f'{passed}/2 for current; elapsed {time.monotonic()-start:.2f} s')
    print('DONE')

if __name__=='__main__':
    with open(HERE/'output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f), T.inference_mode():
        main()
    print('D135 finished; receipts in output.txt')
