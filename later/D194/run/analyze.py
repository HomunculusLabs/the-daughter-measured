"""D194. From this directory: campaign dpy analyze.py
Or run dpy analyze.py --forecast-only, then dpy analyze.py --reveal.
Mixed-only lock is a standalone table; default and --reveal both read it from disk.
CPU, no modifications to weights. No sibling run, results or fit required.
"""
import sys
sys.dont_write_bytecode = True
import csv
from collections import defaultdict, Counter
from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, ROOT, WDIR
import torch as t

t.set_default_dtype(t.float64)
t.set_num_threads(1)
t.set_grad_enabled(False)
FILE = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
START, N, CAP, BS = 194270001, 768, 2048, 32
REPS, RSEED = 4000, 1942767
# Column order early, late, spare i, spare j. Rows U_A, U_B, M_A, M_B.
LAY = t.tensor([[0,0,1,1],[1,1,0,0],[1,0,0,1],[0,1,1,0]])
PERM = t.tensor(list(permutations(range(4))))
assert PERM[0].tolist() == [0,1,2,3] and len(PERM)==24
PANELS = ['main','short','long']
errors = defaultdict(float)
counts = Counter()


def log(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


def sha(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def ck(name, x, y, scaled=False):
    err = (x-y).abs()
    if scaled:
        err = err/(1+abs(y))
        name += '_scaled'
    mx = err.max().item()
    assert mx<=1e-9, (name,mx)
    errors[name] = max(mx,errors[name])


def norm(x):
    return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()


def sample(seeds):
    # Incremental stock sampling following D124's caching scheme; compare the
    # entire probability grid with unmodified forward and literal stock draws.
    b = len(seeds)
    gens = [t.Generator().manual_seed(s) for s in seeds]
    ids = t.zeros(b,80,dtype=t.long)
    ps = t.empty(b,79,384)
    kk = defaultdict(lambda:t.empty(b,80,128))
    vv = defaultdict(lambda:t.empty(b,80,128))
    prev = defaultdict(lambda:t.zeros(b,64))
    def att(key,i):
        query = h @ W[key+'.q'].T
        k = h @ W[key+'.k'].T
        kk[key][:,u] = t.cat([prev[key],k[:,64:]],1)
        prev[key] = k[:,:64]
        return (kk[key][:,:u+1] @ query[:,:,None]).squeeze(-1)/math.sqrt(128)+W['position.'+str(i)][u,:u+1]
    def draw(lp):
        l = lp/.85
        l[...,1] = -t.inf
        return l.softmax(-1)
    for u in range(79):
        x = m.embed[ids[:,u]]
        for layer in (0,1):
            h = norm(x)
            z = 0
            for i in (0,1):
                s = f'layers.{layer}.heads.{i}'
                vv[s][:,u] = h @ W[s+'.v'].T
                a = att(s,i).softmax(-1)
                z = z + (a[:,None] @ vv[s][:,:u+1]).squeeze(1) @ W[s+'.o'].T
            x = x + z
            x = x + (norm(x) @ W[f'layers.{layer}.first'].T).relu() @ W[f'layers.{layer}.second'].T
        h = norm(x)
        joint = t.cat([h @ m.unembed.T + W['bias'][u],att('pointer',2)],1).softmax(1)
        raw = joint[:,:384].scatter_add(1,ids[:,:u+1],joint[:,384:])
        ps[:,u] = raw
        ids[:,u+1] = t.stack([t.multinomial(p,1,generator=g) for p,g in zip(draw(raw.log()),gens)]).flatten()
    lp = m.forward(ids[:,:-1])
    ck('cached_raw',ps,lp.exp())
    ck('cached_draw',draw(ps.log()),draw(lp))
    assert not ids.eq(1).any()
    pages = [m.decode(row) for row in ids.tolist()]
    if seeds[0]==START:
        for a in range(2):
            assert pages[a]==m.generate('~',79,temperature=.85,seed=seeds[a])
            counts['literal']+=1
    return pages


def han(c):
    return '\u4e00'<=c<='\u9fff'


def suff(y):
    return tuple(sum(y.startswith(y[-k:],s) for s in range(len(y)-k)) for k in (1,2,3))


@dataclass(frozen=True)
class Page:
    seed:int
    panel:str
    base:str
    p:int
    q:int
    i:int
    j:int
    ab:str
    @property
    def slots(self):
        return self.p+1,self.q+1,self.i,self.j
    def text(self,h):
        chars=list(self.base)
        for pos,b in zip(self.slots,LAY[h].tolist()):
            chars[pos]=self.ab[b]
        return ''.join(chars)
    def validate(self):
        x = self.base[-1]
        p,q,i,j = self.p,self.q,self.i,self.j
        assert han(x) and len(set(self.ab))==len(self.ab)==2 and x not in self.ab
        assert set(self.ab)<=set(self.base[-10:-1]) and all(map(han,self.ab))
        assert abs(i-j)>=4 and min(abs(k-u) for k in [i,j] for u in [p,q])>=4
        assert self.base[i-1]!=self.base[j-1] and all(han(self.base[k]) for k in self.slots)
        assert q-p>=6 and len(self.base)-1-q>=11
        assert (self.panel=='main' and max(i,j)<q) or (self.panel!='main' and min(i,j)>=q+5)
        rows = [self.text(h) for h in range(4)]
        first=rows[0]
        for h,y in enumerate(rows):
            assert Counter(y)==Counter(first) and y[-10:]==self.base[-10:]
            assert all(y.rfind(k)==first.rfind(k) for k in set(y))
            assert [k for k,c in enumerate(y) if c==x]==[p,q,len(y)-1]
            assert suff(y)==suff(self.base)
            assert y[i-1]!=x and y[j-1]!=x and y[i-1]!=y[j-1]
            assert (y[p+1]==y[q+1])==(h<2) and y[q+1]==self.ab[h%2]
            assert y[max(0,p-3):p+1]==self.base[max(0,p-3):p+1] and y[q-3:q+1]==self.base[q-3:q+1]
        for h in range(2):
            assert {u for u,(a,b) in enumerate(zip(rows[h],rows[h+2])) if a!=b}=={p+1,i}
        assert all(sorted(z[:2])==sorted(z[2:]) for z in zip(*rows))
        return rows


def pairs(s,allowed):
    v = [i for i in allowed if han(s[i])]
    return [(i,j) for i in v for j in v if abs(i-j)>=4 and s[i-1]!=s[j-1]]


def main_template(s,seed):
    r = random.Random(1940000000+seed)
    options=[]
    for u in range(36,80):
        x=s[u]
        if not han(x) or s[:u].count(x)!=2:
            continue
        p,q=s.index(x),s.rfind(x,0,u)
        if q-p<6 or u-q<11 or not all(han(s[k+1]) for k in (p,q)):
            continue
        pool=sorted({c for c in s[u-9:u] if han(c)})
        if len(pool)<2:
            continue
        ps=pairs(s,[k for k in range(1,q) if abs(k-p)>=4 and q-k>=4 and s[k-1]!=x])
        if ps:
            options.append((u,p,q,pool,ps))
    if not options:
        return None
    u,p,q,pool,ps=r.choice(options)
    ab=''.join(r.sample(pool,2))
    i,j=r.choice(ps)
    d=Page(seed,'main',s[:u+1],p,q,i,j,ab)
    if any(s.startswith(d.text(h)) for h in range(2)):
        counts['exact_prior_main']+=1
        return None
    return d


def gap_templates(s,d):
    u,x=len(d.base)-1,d.base[-1]
    b=''.join(c for k,c in enumerate(s) if k and not u-9<=k<u and c not in ('~',x))[:55]
    if len(b)<55:
        counts['gap_no_text']+=1
        return []
    stem='~'+b[:5]
    E=b[5:9]+x+d.ab[0]+b[9:11]
    bridge=b[11:35]
    L=b[35:39]+x+d.ab[1]
    tail=L+b[39:]+d.base[-10:]
    short,long=stem+bridge+E+tail,stem+E+bridge+tail
    q=len(stem+E+bridge)+4
    assert q==42 and len(short)==len(long)==70
    ps=pairs(short,range(q+5,q+18))
    if not ps:
        counts['gap_no_spares']+=1
        return []
    i,j=random.Random(1941000000+d.seed).choice(ps)
    v=[Page(d.seed,k,y,q-g,q,i,j,d.ab) for k,y,g in [('short',short,8),('long',long,32)]]
    if any(s.startswith(f.text(h)) for f in v for h in range(2)):
        counts['exact_prior_gap']+=1
        return []
    for h in range(4):
        a,c=[f.text(h) for f in v]
        assert Counter(a)==Counter(c) and a[38:]==c[38:] and a[:6]==c[:6]
        assert a[30:38]==c[6:14] and a[6:30]==c[14:38] and a.rfind('~')==c.rfind('~')
        assert a[0]==c[0]=='~' and '~' not in a[1:-10]+c[1:-10]
    return v


def select():
    cases=[]
    generated=[]
    for j in range(0,CAP,BS):
        seeds=range(START+j,START+j+BS)
        ss=sample(seeds)
        generated.extend(ss)
        for seed,s in zip(seeds,ss):
            counts['screened']+=1
            d=main_template(s,seed)
            if d is None:
                continue
            cases.append(d)
            cases.extend(gap_templates(s,d))
            counts['main']+=1
            if counts['main']==N:
                break
        if counts['main']==N:
            break
    mixed,unanimous=set(),set()
    for d in cases:
        a,b,c,e=d.validate()
        unanimous.update([a,b]); mixed.update([c,e])
    prefix_overlap=sum(s[:k] in unanimous for s in generated for k in range(37,81))
    log('Generated',len(generated),'screened',counts['screened'],'first',START,'last screened',START+counts['screened']-1,
        'exact prefix U overlap generated',prefix_overlap,'mixed',len(unanimous&mixed),'literal stock matches',counts['literal'])
    assert prefix_overlap==0 and not unanimous&mixed
    assert len(mixed)==len(unanimous)==2*len(cases)
    log('Text exclusions beyond eligibility', {k:counts[k] for k in ['exact_prior_main','gap_no_text','gap_no_spares','exact_prior_gap']})
    for key in PANELS:
        sub=[d for d in cases if d.panel==key]
        assert len(sub)==len({d.seed for d in sub}) and len(sub)>1
        gaps=[d.q-d.p for d in sub]
        log(key,'n',len(sub),'unique X',len(set(d.base[-1] for d in sub)),'min/max old gap',min(gaps),max(gaps),
            't range',min(len(d.base)-1 for d in sub),max(len(d.base)-1 for d in sub), 'q range', min(d.q for d in sub),max(d.q for d in sub))
    log('PASS layouts, recency, counts and balance. Templates',len(cases),'distinct mixed',len(mixed),'distinct held out',len(unanimous))
    return cases


def groups(cases):
    g=defaultdict(list)
    for a,d in enumerate(cases):
        g[len(d.base)].append(a)
    for length,b in sorted(g.items()):
        for r in range(0,len(b),12):
            idx=b[r:r+12]
            ds=[cases[k] for k in idx]
            yield idx,ds,t.tensor([d.slots for d in ds])


def forward(ds,which):
    # Never score padded rows; final hidden state replayed from stock caches.
    ids=t.tensor([m.encode(d.text(h)) for d in ds for h in which])
    assert not ids.eq(1).any()
    c={}
    P=m.forward(ids,c)[:,-1].exp()
    x=m.embed[ids]
    for l in (0,1):
        h=norm(x)
        z=0
        for a in (0,1):
            n=f'layers.{l}.heads.{a}'
            z=z+c[n] @ (h @ W[n+'.v'].T) @ W[n+'.o'].T
        x=x+z+c[f'layers.{l}.mlp'] @ W[f'layers.{l}.second'].T
    x=norm(x)
    q=x[:,-1] @ W['pointer.q'].T
    k=x @ W['pointer.k'].T
    key=t.cat([t.nn.functional.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]],-1)
    u=x.shape[1]-1
    z=(q[:,None]*key).sum(-1)/math.sqrt(128)+W['position.2'][u,:u+1]
    ck('stock_scores',z,m._scores(x,'pointer',2)[:,-1])
    S=z.exp()
    V=(x[:,-1] @ m.unembed.T+W['bias'][u]).exp()
    total=S.sum(1)+V.sum(1)
    g=c['copy'][:,-1].sum(1)
    ck('stock_gate',S.sum(1)/total,g)
    ck('stock_slot_probs',S/total[:,None],c['copy'][:,-1])
    ck('stock_merged',V.scatter_add(1,ids,S)/total[:,None],P)
    return tuple(a.reshape(len(ds),len(which),*a.shape[1:]) for a in [q,key,S,V,g])


def forecast(S,V,g,slots):
    # Input rows M_A=BA AB, M_B=AB BA and nothing else. Predictions in pp.
    b=S.shape[0]
    assert S.shape[1]==V.shape[1]==g.shape[1]==2
    ed=S.gather(2,slots[:,None,:].expand(-1,2,-1))
    label_source=LAY[2:].T
    by=ed.transpose(1,2).gather(2,label_source[None].expand(b,-1,-1))
    # Reposition the A/B pair, not its label. Full shuffle including identity.
    byp=by[:,PERM]
    assigned=t.where(LAY[None,None].bool(),byp[:,:,None,:,1],byp[:,:,None,:,0])
    ck('identity_recovers_mixed_four_bids',assigned[:,0,2:],ed,True)
    stay=S.mean(1).scatter(1,slots,0.).sum(-1)
    v=V.mean(1).sum(-1)
    s=assigned.sum(-1)+stay[:,None,None]
    gt=s/(s+v[:,None,None])
    ck('mean_background',s[:,0,2:],ed.sum(-1)+stay[:,None],True)
    ck('zero_raw_at_all_permutations',s[:,:,:2].mean(-1),s[:,:,2:].mean(-1),True)
    dd=100*(gt[:,:,:2]-gt[:,:,2:])
    held=100*(gt[:,:,:2]-g[:,None])
    adv=by[:,:,0]-by[:,:,1]
    e=adv[:,0]-adv[:,2]; l=adv[:,1]-adv[:,3]
    a=(s[:,0,0]-s[:,0,1])/2
    z=(s[:,0,2]-s[:,0,3])/2
    T=S.sum(-1).mean(1)+v
    ck('total_of_mixed',T,s[:,0].mean(1)+v,True)
    ck('product_identity',(a/T)**2-(z/T)**2,(e/T)*(l/T))
    analytic=-100*v*T*e*l/((T*T-a*a)*(T*T-z*z))
    ck('gate_formula',analytic,dd[:,0].mean(1))
    ck('shuffle_symmetry',dd.mean((1,2)),0.)
    return dict(mixg=g, bg=stay, Vbar=v,Tbar=T, table=by, edge=t.stack([e,l],1),
                sfix=s[:,0],gfix=gt[:,0], d=dd, held=held)


def put(buf,part,ii,n):
    for key,z in part.items():
        if key not in buf:
            buf[key]=t.full((n,*z.shape[1:]),t.nan)
        buf[key][ii]=z


def flat(data):
    v={}
    for name,z in data.items():
        assert t.isfinite(z).all(),name
        if z.ndim==1:
            v[name]=z
        else:
            for j,c in enumerate(z.flatten(1).unbind(1)):
                v[f'{name}_{j}']=c
    return v


def save(name,cases,data):
    cols=flat(data)
    with open(name,'w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['seed','panel','base_json','p','q','i','j','AB']+list(cols))
        for d,row in zip(cases,t.stack(list(cols.values()),1).tolist()):
            w.writerow([d.seed,d.panel,json.dumps(d.base,ensure_ascii=False),d.p,d.q,d.i,d.j,d.ab]+row)
    log(name,'rows',len(cases),'columns',len(cols)+8,'sha256',sha(name))


def lock():
    log('2026-12-27 prereg note: corrected ~ placement assertion for protected suffix before scoring; restart, no filters added.')
    log('4 editable positions, 2 winners,',len(PERM),'position permutations; 4 x 4 raw donor matrix; +0.10 nat control; analytic pooled forecast 0.')
    log('PHASE I: sampling stock, then scoring ONLY M_A=BA and M_B=AB. No U evaluation.')
    cases=select()
    pred={}
    for ii,ds,slots in groups(cases):
        _,_,S,V,g=forward(ds,[2,3])
        put(pred,forecast(S,V,g,slots),ii,len(cases))
    save('forecast.tsv',cases,pred)
    log('Ordering U_A, U_B, M_A, M_B; d/held flattened permutation-major then winner A,B; table by slot then label A,B. Gates raw, effects pp.')
    for p in PANELS:
        ix=[j for j,d in enumerate(cases) if d.panel==p]
        for typ in ['d','held']:
            a=pred[typ][ix,0]
            log('LOCK',p,typ,'predicted pp',f'd_A {a[:,0].mean():+.6f} d_B {a[:,1].mean():+.6f} d {a.mean():+.6f} abs_single {a.abs().mean():.6f}')
    log('First template cue',cases[0].base[-1],'labels',cases[0].ab,'seed',cases[0].seed)
    log('LOCK first template U_A U_B M_A M_B plug-in gates',' '.join(f'{x:.8f}' for x in pred['gfix'][0]))
    log('LOCK first template primary d_A d_B pp',' '.join(f'{x:+.6f}' for x in pred['d'][0,0]))
    log('PASS mixed-only checks',dict(errors))
    assert sha(FILE)==EXPECTED
    log('FORECAST_LOCK',sha('forecast.tsv'),sha('PREREG.md'),sha('analyze.py'))


def load_lock():
    cases=[]; vals=[]
    with open('forecast.tsv',encoding='utf8') as f:
        r=csv.reader(f,delimiter='\t')
        names=next(r)[8:]
        for row in r:
            cases.append(Page(int(row[0]),row[1],json.loads(row[2]),*map(int,row[3:7]),row[7]))
            vals.append([float(x) for x in row[8:]])
    a=t.tensor(vals)
    keys={'mixg':(2,),'bg':(),'Vbar':(),'Tbar':(),'table':(4,2),'edge':(2,),'sfix':(4,), 'gfix':(4,),'d':(24,2),'held':(24,2)}
    z={}; j=0
    for k,shape in keys.items():
        width=math.prod(shape)
        z[k]=a[:,j:j+width].reshape(len(a),*shape)
        j+=width
    assert names==list(flat(z)) and a.shape[1]==j
    return cases,z


def cross(ds,slots,locked):
    Q,K,S,V,g=forward(ds,[0,1,2,3])
    # Confirm exactly the saved forecasts up to numerical replay tolerance;
    # only the deserialized versions are used for evaluation.
    replay=forecast(S[:,2:],V[:,2:],g[:,2:],slots)
    for k,z in replay.items():
        ck('forecast_replay_'+k,z,locked[k],True)
    b,_,L=S.shape
    shat,vhat=locked['sfix'][:,:2],locked['Vbar'][:,None]
    Tbar=locked['Tbar']
    Ghat=locked['gfix']
    Sc=S.sum(-1); Vc=V.sum(-1); T=Sc+Vc
    ck('common_joint_scale',Tbar,T[:,2:].mean(1),True)
    y=(g[:,:2]-g[:,2:])*100
    out={'g':g,'S':Sc,'V':Vc,'y':y,'e':y-locked['d'][:,0],'held_e':y-locked['held'][:,0]}
    # The raw interaction per page/treatment, pooling winners before dividing.
    Sp=Sc.reshape(-1,2,2).mean(-1); Vp=Vc.reshape(-1,2,2).mean(-1)
    pool=Sp/(Sp+Vp)
    out['pooled']=100*(pool[:,0]-pool[:,1])
    boost=S[:,:2]*math.exp(.10)
    boosted=boost.sum(-1)/(boost.sum(-1)+Vc[:,:2])
    ck('positive_logit',t.logit(boosted)-t.logit(g[:,:2]),.10)
    assert (boosted>g[:,:2]).all()
    out['positive']=100*(boosted-g[:,:2])
    # F[seed, query history, key history, position] in unnormalized units.
    F=(t.einsum('bad,bjtd->bajt',Q,K)/math.sqrt(128)+W['position.2'][L-1,:L]).exp()
    diag=lambda x:x.diagonal(dim1=1,dim2=2).transpose(1,2)
    ck('raw_cross_diagonal',diag(F),S,True)
    row,col=F.mean(2),F.mean(1)
    joint=F-row[:,:,None]-col[:,None]+F.mean((1,2),keepdim=True)
    ck('row_center',joint.mean(2)/Tbar[:,None,None],0.)
    ck('col_center',joint.mean(1)/Tbar[:,None,None],0.)
    # alpha weights the M_A donor, (1-alpha) weights M_B. At an edited
    # position take exactly the same-label donor, at other positions average.
    alpha=t.full((b,2,L),.5)
    alpha.scatter_(2,slots[:,None].expand(-1,2,-1),(LAY[:2]==LAY[2]).double()[None].expand(b,-1,-1))
    ck('marginals',alpha.sum(1),1.)
    def donate(x):
        return alpha*x[:,2:3]+(1-alpha)*x[:,3:4]
    def residual(x):
        r=x[:,:2]-donate(x)
        ck('raw_interaction_balance',r.mean(1),x[:,:2].mean(1)-x[:,2:].mean(1),True)
        return r
    ck('matched_donor_reconstruction',donate(S).sum(-1),shat,True)
    pieces={'Q':residual(row),'K':residual(col),'QxK':residual(diag(joint)),'all':residual(S)}
    ck('raw_decomposition',(pieces['Q']+pieces['K']+pieces['QxK'])/Tbar[:,None,None],pieces['all']/Tbar[:,None,None])
    pos=t.arange(L)[None,None,:]==slots[:,:,None]
    masks={'early':pos[:,0],'late':pos[:,1],'spares':pos[:,2:].any(1),'other':~pos.any(1)}
    assert (sum(x.int() for x in masks.values())==1).all()
    den=(shat+vhat)*T[:,:2]
    for name,r in pieces.items():
        total=r.sum(-1)
        out['raw_'+name]=total
        out['pct_'+name]=100*total/Tbar[:,None]
        out['gate_'+name]=100*total*vhat/den
        for label,mask in masks.items():
            out['pct_'+name+'_'+label]=100*(r*mask[:,None]).sum(-1)/Tbar[:,None]
        ck('region_sum_'+name,sum(out['pct_'+name+'_'+label] for label in masks),out['pct_'+name])
    for label in ['early','late']:
        mask=masks[label][:,None]
        num=(pieces['K']*mask).sum(-1)
        denom=((col[:,:2]+donate(col))*mask).sum(-1)*.5
        out['local_K_'+label]=100*num/denom
    gap=[j for j,d in enumerate(ds) if d.panel!='main']
    if gap:
        ck('causal_early_K',out['local_K_early'][gap],0.)
        # M_A and U_A (also M_B and U_B) have identical labels at the later
        # position and their prefixes through there differ at p+1 only.
        for j in gap:
            d=ds[j]
            for h in [0,1]:
                a,b0=d.text(h),d.text(h+2)
                assert [k for k in range(d.q+2) if a[k]!=b0[k]]==[d.p+1]
    dv=Vc[:,:2]-vhat
    out['raw_V']=dv
    out['pct_V']=100*dv/Tbar[:,None]
    out['gate_V']=-100*dv*shat/den
    out['gate_baseline']=100*(Ghat[:,2:]-g[:,2:])
    gu=out['gate_Q']+out['gate_K']+out['gate_QxK']+out['gate_V']
    ck('held_gate_decomp',gu,out['held_e'])
    ck('primary_gate_decomp',gu+out['gate_baseline'],out['e'])
    ck('pooled_formula',out['pooled'],100*(Vp[:,1]*(Sp[:,0]-Sp[:,1])-Sp[:,1]*(Vp[:,0]-Vp[:,1]))/((Sp+Vp).prod(1)))
    return out


def boot(data,level=.95):
    # Every paired quantity uses the SAME resamples for a given panel size.
    x=t.stack(list(data.values()),1)
    n=len(x)
    assert x.ndim==2 and t.isfinite(x).all()
    gen=t.Generator().manual_seed(RSEED)
    grid=t.randint(n,(REPS,n),generator=gen)
    w=t.zeros(REPS,n).scatter_add_(1,grid,t.ones_like(grid,dtype=x.dtype))
    draws=(w @ x)/n
    q=(1-level)/2
    lo,hi=t.quantile(draws,t.tensor([q,1-q]),dim=0)
    return dict(zip(data,t.stack([x.mean(0),lo,hi],1).tolist()))


def line(name,v):
    return f'{name:36s} {v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]'


def planning(name,v,crit=1.96):
    sd=v.std().item()
    log(f'{name} SD {sd:.6f} SE {sd/math.sqrt(len(v)):.6f} normal MDE {(crit+.84)*sd/math.sqrt(len(v)):.6f}')


def report(panel,F,R):
    y=R['y']; n=len(y)
    clear={}
    v={'g_mixed':100*R['g'][:,2:].mean(1),'g_unanimous':100*R['g'][:,:2].mean(1),
       'd_actual':y.mean(1),'pooled_actual':R['pooled'], 'division_gap':y.mean(1)-R['pooled'],
       'pos_ctrl':R['positive'].mean(1),'abs_actual_single':y.abs().mean(1),
       'winner_sign_flip_pct':100*(y.prod(1)<0).double()}
    log('\n'+panel,'n',n,'pp for effects; rates and levels in %. 95% whole-seed intervals.')
    log('fixed = background held constant across all arms. held = subtract observed mixed gates.')
    log('shuffle MAE is exact expected loss, not loss after averaging shuffles. Sign strict. Positive skill means lower MAE.')
    for kind,var in [('fixed','d'),('held','held')]:
        P=F[var] # n, permutation, A/B
        for label,h in [('A',0),('B',1),('balanced',None),('single',-1)]:
            head=kind+'_'+label+'_' 
            if h is None:
                true=y.mean(1,keepdim=True); pred=P.mean(2,keepdim=True)
            elif h==-1:
                true=y; pred=P
            else:
                true=y[:,h:h+1]; pred=P[:,:,h:h+1]
            est=pred[:,0]
            err=true-est
            loss=err.abs().mean(1); zero=true.abs().mean(1)
            sh_loss=(true[:,None]-pred).abs().mean((1,2))
            if label!='single':
                v[head+'actual']=true.mean(1)
                v[head+'forecast']=est.mean(1)
                v[head+'error']=err.mean(1)
                v[head+'shuffle_mean']=pred.mean((1,2))
            v[head+'sign_pct']=100*(true*est>0).double().mean(1)
            v[head+'shuffle_sign_pct']=100*(true[:,None]*pred>0).double().mean((1,2))
            v[head+'mae']=loss
            v[head+'shuffle_mae']=sh_loss
            v[head+'zero_mae']=zero
            v[head+'skill_shuffle']=sh_loss-loss
            v[head+'skill_zero']=zero-loss
            v[head+'skill_80pct']=.8*zero-loss
            corr=t.corrcoef(t.stack([true.flatten(),est.flatten()]))[0,1]
            log(f'{kind} {label} Pearson r={corr:.6f}  MAE/zero={loss.mean()/zero.mean():.6f} MAE/shuffle={loss.mean()/sh_loss.mean():.6f}   ties y={int((true==0).sum())} pred={int((est==0).sum())}')
    v['both_sign_pct']=100*(y*F['d'][:,0]>0).all(1).double()
    same=F['edge'].prod(1)>0
    assert t.equal(same,F['d'][:,0].mean(1)<0)
    v['aligned_pct']=100*same.double()
    for a,title in [(same,'aligned'),(~same,'opposed_or_tied')]:
        if a.any():
            log(f'{title} n={int(a.sum())} mean fixed d={F["d"][a,0].mean():+.6f} actual d={y[a].mean():+.6f} pp')
    stats=boot(v)
    for k,triple in stats.items():
        log(line(k,triple))
    planning('balanced gate (pp)',y.mean(1))
    planning('balanced error (pp)',R['e'].mean(1))
    planning('single skill shuffle (pp)',v['fixed_single_skill_shuffle'])
    if panel=='main':
        low=lambda name:stats[name][1]
        high=lambda name:stats[name][2]
        c1=high('d_actual')<0 and high('fixed_balanced_forecast')<0 and low('fixed_balanced_error')>-.0400 and high('fixed_balanced_error')<.0400
        c2=low('fixed_balanced_skill_shuffle')>0 and low('fixed_balanced_skill_zero')>0
        winners=[]
        for a in ['A','B']:
            key='fixed_'+a+'_'
            winners.append(low(key+'sign_pct')>65 and low(key+'skill_80pct')>0 and low(key+'skill_shuffle')>0)
        c3=all(winners)
        score=sum([c1,c2,c3])
        fail=low('d_actual')>0 or all(high('fixed_'+a+'_skill_shuffle')<0 for a in ['A','B'])
        verdict=('DESCRIPTIVE' if n<512 else 'REFUTED' if fail else 'SUPPORTED' if score==3 else 'PARTIALLY SUPPORTED' if score else 'NO SUPPORT')
        log('Registered: 1 negative and calibrated within ±0.0400 pp',c1,'2 balanced MAE lower vs shuffle and zero',c2,
            '3 both winner signs >65%, MAE <80% zero & better than shuffle',c3,'A,B',winners)
        log(f'MAIN VERDICT {verdict} {score}/3')
    # Raw and scaled interactions. Prefix 'mag' takes abs of the within-seed
    # balanced result. Prefix 'wabs' averages the two absolute winner effects.
    h={}
    for k,z in R.items():
        if k.startswith(('raw_','pct_','local_','gate_')):
            h[k]=z.mean(1)
            h['mag_'+k]=z.mean(1).abs()
            h['wabs_'+k]=z.abs().mean(1)
    for k,z in [('primary_gate_err',R['e']),('held_gate_err',R['held_e'])]:
        h[k]=z.mean(1); h['mag_'+k]=z.mean(1).abs(); h['wabs_'+k]=z.abs().mean(1)
    log(panel,'RAW: raw_ native exp units; pct_ % of template mean mixed joint bid; local_K % of mean local bid at same label, query averaged; gate_ pp.')
    log('Q and K are main effects averaged over opposite donors; QxK = doubly centered remainder. mag=absolute balanced; wabs=mean absolute winner.')
    raw=boot(h)
    for k,triple in raw.items():
        log(line(k,triple))
    clear.update(h)
    clear.update(d_actual=v['d_actual'],d_forecast=v['fixed_balanced_forecast'],abs_actual_single=v['abs_actual_single'])
    return clear


def compare(short,long):
    names=['mag_primary_gate_err','wabs_pct_K_late','primary_gate_err','wabs_primary_gate_err','mag_held_gate_err','held_gate_err','wabs_held_gate_err',
           'pct_all','mag_pct_all','wabs_pct_all','mag_raw_all','mag_pct_K_late','pct_K_late','wabs_local_K_late','mag_local_K_late',
           'mag_pct_Q','mag_pct_K','mag_pct_QxK','mag_pct_V','d_actual','d_forecast','abs_actual_single']
    diff={k:long[k]-short[k] for k in names}
    log('\nGAP paired long - short (32 - 8); 97.5% seed intervals, first two registered; others descriptive.')
    C=boot(diff,.975)
    for k,v in C.items():
        log(line(k,v))
    for k in names[:2]:
        v=C[k]
        dec='DESCRIPTIVE' if len(diff[k])<512 else 'SHRINKAGE' if v[2]<0 else 'REVERSAL (increase)' if v[1]>0 else 'UNRESOLVED'
        log(f'GAP {k} {dec}: short {short[k].mean():.6f} long {long[k].mean():.6f} diff {v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]')
        planning('paired '+k,diff[k],2.2414)


def reveal():
    keys=[s for s in Path('output.txt').read_text().splitlines() if s.startswith('FORECAST_LOCK ')]
    assert len(keys)==1
    locksha=keys[0].split()[1:]
    def hashes(): return [sha(k) for k in ['forecast.tsv','PREREG.md','analyze.py']]
    assert hashes()==locksha
    cases,forecast_data=load_lock()
    log('PHASE II: lock read from disk and matched before first held-out evaluation',locksha)
    results={}
    for ii,ds,slots in groups(cases):
        part=cross(ds,slots,{k:z[ii] for k,z in forecast_data.items()})
        put(results,part,ii,len(cases))
    save('outcomes.tsv',cases,results)
    log('First template gates actual U_A U_B M_A M_B',' '.join(f'{x:.8f}' for x in results['g'][0]))
    log('First template d_A d_B pp actual',' '.join(f'{x:+.6f}' for x in results['y'][0]))
    for j in range(4):
        log(['AA','BB','BA','AB'][j],json.dumps(cases[0].text(j),ensure_ascii=False))
    log('PASS cross checks; max absolute error (scaled = divide by 1+abs(reference)), tol 1e-9:')
    for key,err in sorted(errors.items()):
        log(f'{key:<40s} {err:.3e}')
    log('Bootstrap coupled by seed',REPS,'draws with seed',RSEED,'percentile intervals. Signed residuals actual minus prediction.')
    vals={}; ids={}
    for panel in PANELS:
        idx=[j for j,d in enumerate(cases) if d.panel==panel]
        ids[panel]=[cases[j].seed for j in idx]
        vals[panel]=report(panel,{k:z[idx] for k,z in forecast_data.items()},{k:z[idx] for k,z in results.items()})
    assert ids['short']==ids['long'] and set(ids['short'])<=set(ids['main'])
    compare(vals['short'],vals['long'])
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf8')
    log('Separate poem 20261227 sha256',sha('poem.txt'))
    log('FORECAST_END',*hashes())
    log('model.safetensors SHA256 end',sha(FILE))
    assert hashes()==locksha and sha(FILE)==EXPECTED
    log('PASS design, forecast lock, reconstruction, positive sensitivity, crossed arithmetic and SHA256 checks.')


def run(mode):
    global m,W
    assert sha(FILE)==EXPECTED
    if mode!='--reveal':
        log('D194 | Daughter EIM-1 | independent slot bids | design follows D124; fresh seeds 2026-12-27')
        log('model.safetensors SHA256 start',sha(FILE))
        log('PREREG.md',sha('PREREG.md'),'analyze.py',sha('analyze.py'),'daughter.py',sha(Path(ROOT)/'daughter.py'))
        log('Power: prior SD 0.36907 pp; 768 seeds normal MDE 0.037289 pp; expected error SD 0.20 MDE 0.020207; unadjusted gap SD 0.25 MDE 0.025259 pp.')
        log('Stock ~ + 79 draws at 0.85; cap',CAP,'t=36..79; old gap >=6 and latest >=11 back. X Han. Gap probes E plus 24 tokens, both spares after latest.')
    m=load(threads=1); W=m.W
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    assert len(m.vocab)==384 and m.id['~']==0 and m.id['＊']==1
    log('Runtime',mode,t.__version__,'CPU',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
    if mode!='--reveal':
        lock()
    if mode!='--forecast-only':
        reveal()


if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'both'
    assert mode in ('both','--reveal','--forecast-only')
    with open('output.txt','a' if mode=='--reveal' else 'w',encoding='utf8') as out:
        run(mode)
