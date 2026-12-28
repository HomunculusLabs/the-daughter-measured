"""D191. From the run directory run dispatcher/dpy analyze.py"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import WDIR, ROOT, load, torch as t

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
START = time.monotonic()
WEIGHTS = Path(WDIR)/'model.safetensors'
CFG = Path(WDIR)/'config.json'
LEX = Path('../20261227-burn-D122/lexicon.tsv')
REAL = Path('../20261225-wave7-D53/poems.jsonl.gz')
PINS = {WEIGHTS:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        CFG:'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
        LEX:'ca812bed74f03a36915636b733bc9c205f48732b386c9829697d707578ec7eb4',
        REAL:'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf',
        Path('PREREG.md'):'4764ecbcfd66a6217472db9bc10fdfbd5b402300e91c0a1fe1e65438479602ae'}
ORD = ('TT','TN','NT','NN')
SYM = {'T':'~', 'N':'\n'}
PROBES = '我你愛月'
H = 'layers.1.heads.1'
SCALE = math.sqrt(128)
ERR = defaultdict(float)
COUNTS = Counter()

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def log(*a): print(*a, file=out, flush=True)
def stage(msg):
    z=f'{msg}  elapsed={time.monotonic()-START:.2f}s'; print(z,flush=True); log(z)

def audit(label):
    r={p:sha(p) for p in (*PINS,Path('analyze.py'),Path(ROOT)/'daughter.py')}
    for p,h in r.items(): log(label,p.name,'sha256',h)
    assert all(r[p]==v for p,v in PINS.items()); return r

def check(name,x,y=0.):
    e=(x-y).abs().max().item(); assert e < 1e-10, (name,e)
    ERR[name]=max(ERR[name],e); COUNTS[name]+=1

def rms(x): return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def proj(x,key): return x@W[key].T
def shift(k):
    ks=k.clone(); ks[:,0,:64]=0; ks[:,1:,:64]=k[:,:-1,:64]; return ks

def mlp(x,i=1): return x+proj(proj(rms(x),f'layers.{i}.first').relu(),f'layers.{i}.second')
def finish(b,w): return rms(mlp(b+w))
def K(b,w): return finish(b,w) @ W['pointer.k'][:64].T
def dot(x,y): return (x*y).sum(-1)/SCALE
def mag(x): return x.norm(dim=-1,keepdim=True)
def unit(x): return x/mag(x)
def equalize(x,y):
    m=(mag(x)+mag(y))/2; return unit(x)*m,unit(y)*m

def headtrace(ids):
    x=m.embed[ids]; n=ids.shape[1]; mask=t.ones(n,n,dtype=t.bool).triu(1)
    for i in (0,1):
        u=rms(x); a=[]
        for j in (0,1):
            name=f'layers.{i}.heads.{j}'
            q=proj(u,name+'.q'); k=shift(proj(u,name+'.k')); v=proj(u,name+'.v')
            scores=q @ k.transpose(-2,-1)/SCALE + W[f'position.{j}'][:n,:n]
            att=scores.masked_fill(mask,-t.inf).softmax(-1)
            a.append(proj(att@v,name+'.o'))
        if not i: x=mlp(x+(a[0]+a[1]),0)
    b=x+a[0]; w=a[1]
    return b,w,finish(b,w),att

class Frame(NamedTuple):
    group:int
    source:int
    origin:str
    A:str
    B:str
    C:str
    def text(self,o): return '~'+self.A+'。'+SYM[o[0]]+self.B+'。'+SYM[o[1]]+self.C+'。'
    def layout(self): return len(self.A),len(self.B),len(self.C)

def fixed(long=False):
    frames=[]
    with LEX.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            a=('' if long else r['pad'])+r['inactive1']+r['inactive2']+r['C']
            c=(r['pad'] if long else '')+r['E']
            fr=Frame(int(r['id']),int(r['first_seed']),'-',a,r['D'],c)
            assert fr.group==len(frames) and len(fr.text('TT'))==42
            assert len({a[-1],fr.B[-1],c[-1]})==3
            frames.append(fr)
    assert len(frames)==256; return frames

def matched():
    # Exact match by original three stop positions; no outcome examined after the third.
    rx=re.compile(r'^~([一-鿿]+)。([~\n])([一-鿿]+)。([~\n])([一-鿿]+)。')
    groups=defaultdict(lambda:{o:[] for o in ORD}); avail=Counter(); rev={v:k for k,v in SYM.items()}
    first=53000001
    with gzip.open(REAL,'rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            s=json.loads(line); mm=rx.match(s)
            if not mm: continue
            a,x,b,y,c=mm.groups(); o=rev[x]+rev[y]; fr=Frame(-1,first+i,o,a,b,c)
            assert fr.text(o)==mm[0] and len(s)==81
            groups[fr.layout()][o].append(fr); avail[o]+=1
    assert i+1==290000
    rng=random.Random(191122); quartets=[]
    for layout,d in sorted(groups.items()):
        for o in ORD: rng.shuffle(d[o])
        quartets.extend(zip(*(d[o] for o in ORD)))
    selected=rng.sample(quartets,min(256,len(quartets)))
    frames=[]
    for j,q in enumerate(selected):
        assert len({fr.layout() for fr in q})==1 and tuple(fr.origin for fr in q)==ORD
        frames.extend(fr._replace(group=j) for fr in q)
    assert len(set(x.source for x in frames))==len(frames)>0
    log('D53 bare ~ draws=80 temp=0.85 source pages',i+1,'eligible',dict(avail),'distinct layouts',len(groups),'available disjoint quartets',len(quartets))
    log('Matched quartets',len(selected),'pages',len(frames),'per origin',len(selected),'distinct retained layouts',len({fr.layout() for fr in frames}), 'layout modes',Counter(q[0].layout() for q in selected).most_common(6))
    log('Han lengths min/median/max by line',[(min(v),sorted(v)[len(v)//2],max(v)) for v in zip(*(fr.layout() for fr in frames))])
    seeds=[fr.source for fr in frames[:4]+frames[-4:]]; chosen={}
    with gzip.open(REAL,'rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            if i+first in seeds: chosen[i+first]=json.loads(line)
    for seed in seeds: assert m.generate('~',80,temperature=.85,seed=seed)==chosen[seed]
    log('Matched stock replay PASS',len(seeds),'seeds',seeds)
    return frames

class Batch:
    """In memory: row indices are flattened (page,XY), fields reshaped back as needed."""
    def __init__(self,fr):
        self.n=n=len(fr); texts=[f.text(o) for f in fr for o in ORD]; L=max(map(len,texts))
        self.ids=I=t.tensor([m.encode(s.ljust(L,'~')) for s in texts]); assert not I.eq(1).any() and L<=128
        rr=t.arange(4*n); self.rr=rr
        self.r=r=t.tensor([len(s)-1 for s in texts]); self.a=a=t.tensor([s.index('。') for s in texts]); self.b=b=t.tensor([s.index('。',j+1) for s,j in zip(texts,a.tolist())])
        self.slots=sl=t.stack([a+1,b+1],1); self.opp=opp=rr^2
        assert all(s.count('。')==3 for s in texts)
        assert (I[rr,r]==DOT).all() and (I[rr,b]==DOT).all() and (I[rr,a]==DOT).all()
        assert ((I!=I[opp]).sum(1)==1).all() and ((I!=I[rr^1]).sum(1)==1).all()
        assert t.equal(I[rr[:,None],sl],t.tensor([[m.id[SYM[x]] for x in o] for o in ORD]*n))
        assert (sl[:,1]<r).all()
        self.pos=W['position.2'][r[:,None],sl]
        self.base,self.write,self.y,self.att=headtrace(I)
        self.q=proj(self.y[rr,r],'pointer.q'); self.qfirst=proj(self.y[rr,a],'pointer.q')
        self.key=shift(proj(self.y,'pointer.k'))[rr[:,None],sl]
        self.s=dot(self.q[:,None],self.key)+self.pos
        self.qs=self.q.view(n,4,128)[:,:,:64]; self.qm=self.qs.mean(1)
        self.B=self.base[rr,b].view(n,4,128)[:,::2]; self.U=self.write[rr,b].view(n,4,128)[:,::2]
        self.kT=K(self.B,self.U[:,0:1]); self.kN=K(self.B,self.U[:,1:2])
        self.dk=self.kN-self.kT; self.avg=self.dk.mean(1)
        self.orientation=t.tensor([1.,1.,-1.,-1.]).repeat(n)
        self.actual=dot(self.q[:,:64],self.dk.reshape(-1,64).repeat_interleave(2,0))
        self.offy=finish(self.base,0.)
        self.offk=shift(proj(self.offy,'pointer.k'))[rr[:,None],sl]
        self.offscore=dot(self.q[:,None],self.offk)+self.pos
        self.rest=dot(self.q[:,:64],self.key[:,1,:64]-self.offk[:,1,:64])
    def checks(self):
        I,a,b,r,i,z=self.ids,self.a,self.b,self.r,self.rr,self.opp
        for name,v in [('base',self.base),('write',self.write)]:
            check(name+'_at_first',v[i,a],v[z,a]); check(name+'_at_second_Y',v[i,b],v[i^1,b])
        check('sham_first_q',self.qfirst,self.qfirst[z]); check('invariant_shift_to_first',self.key[:,0,:64],self.key[z,0,:64])
        check('invariant_shift_to_second_Y',self.key[:,1,:64],self.key[i^1,1,:64]); check('invariant_first_key_Y',self.key[:,0],self.key[i^1,0])
        check('fixed_positions',self.pos,self.pos[z]); check('self_patch',K(self.base[i,b],self.write[i,b]),self.key[:,1,:64])
        dz=self.write[z,a]-self.write[i,a]
        sham=K(self.base[i,a],self.write[z,a]); check('pre_first_sham_s1',dot(self.q[:,:64],sham-self.key[:,0,:64]))
        sham2=K(self.base[i,b],self.write[i,b]+dz); check('pre_first_sham_displacement_s2',dot(self.q[:,:64],sham2-self.key[:,1,:64]))
        check('Y_only_sham',K(self.base[i,b],self.write[i^1,b]),self.key[:,1,:64])
        for name,mod,y in [('stock',m,self.y),('zero',m0,self.offy)]:
            cache={}; lp=mod.forward(I,cache)[i,r]; c=cache['copy'][i,r]
            if name=='stock': check('L1H1_attention',self.att,cache[H])
            q=proj(y[i,r],'pointer.q'); k=shift(proj(y,'pointer.k'))
            raw=dot(q[:,None],k)+W['position.2'][r,:I.size(1)]
            raw.masked_fill_(t.arange(I.size(1))[None]>r[:,None],-t.inf)
            check(name+'_API_scores',raw[i[:,None],self.slots],mod._scores(y,'pointer',2)[i[:,None],r[:,None],self.slots])
            scores=y[i,r]@mod.unembed.T+W['bias'][r]
            probs=t.cat([scores,raw],1).softmax(1); prob=probs[:,:384].scatter_add(1,I,probs[:,384:])
            check(name+'_API_logp',prob.log(),lp); check(name+'_API_copy',probs[:,384:],c)
            check(name+'_copy_future',cache['copy'].triu(1))
            if name=='stock':
                sub=c[i[:,None],self.slots]; check('two_slot_log_odds',sub[:,1].log()-sub[:,0].log(),self.s[:,1]-self.s[:,0]); check('conditional',sub[:,1]/sub.sum(1),self.s.softmax(1)[:,1])
            else: check('zero_K',k[i[:,None],self.slots],self.offk)
        # Full-sequence replay: intervening at b also changes b's OWN current half.
        # Read just the target and control slots, then separately implement the edge-only edit.
        allw=self.write.clone(); allw[i,b]=self.write[z,b]; y=finish(self.base,allw)
        ss=m._scores(y,'pointer',2)[i[:,None],r[:,None],self.slots]
        check('full_patch_API_s1',ss[:,0],self.s[:,0]); check('full_patch_API_s2',ss[:,1]-self.s[:,1],self.actual*self.orientation)
        check('full_patch_Q',proj(y[i,r],'pointer.q'),self.q)
        keys=shift(proj(self.y,'pointer.k')); patched=keys.clone(); patched[i,b+1,:64]=K(self.base[i,b],self.write[z,b])
        delta=dot(self.q[:,None],patched-keys); expected=t.zeros_like(delta); expected[i,b+1]=self.actual*self.orientation
        check('only_one_slot',delta,expected); check('follower_current_untouched',patched[:,:,64:],keys[:,:,64:])
        check('relative_equals_raw',ss[:,1]-ss[:,0]-(self.s[:,1]-self.s[:,0]),self.actual*self.orientation)
        COUNTS['crossed_rows']+=len(i)
    def primary(self):
        d={}; n=self.n; q=self.qs; k=self.key.view(n,4,2,128); s=self.s.view(n,4,2); p=self.pos.view(n,4,2)
        score=dot(q[:,:,None,:],self.dk[:,None,:,:]); avg=score.mean(2)
        check('average_base',avg,dot(q,self.avg[:,None]))
        by=self.base[self.rr,self.b].view(n,4,128)[:,1::2]
        wy=self.write[self.rr,self.b].view(n,4,128)[:,1::2]
        check('common_Y',self.dk,K(by,wy[:,1:2])-K(by,wy[:,0:1]))
        d['first']=dot(self.qfirst[::4,:64],self.avg); d['pool']=avg.mean(1)
        d['agree']=(avg[:,0]+avg[:,3])/2; d['conflict']=(avg[:,1]+avg[:,2])/2
        d['conflict-agree']=d['conflict']-d['agree']; d['QYdiff']=avg[:,1::2].mean(1)-avg[:,::2].mean(1)
        d['QXdiff']=avg[:,2:].mean(1)-avg[:,:2].mean(1)

        d['write_T_length']=mag(self.U[:,0])[:,0]; d['write_N_length']=mag(self.U[:,1])[:,0]
        d['write_delta_length']=mag(self.U[:,1]-self.U[:,0])[:,0]
        d['K_T_length']=mag(self.kT).mean(1)[:,0]; d['K_N_length']=mag(self.kN).mean(1)[:,0]
        d['K_delta_length']=mag(self.dk).mean(1)[:,0]; d['q_length']=mag(q).mean(1)[:,0]
        diff=s[:,:,1]-s[:,:,0]; P=diff.sigmoid(); offgap=(self.offscore[:,1]-self.offscore[:,0]).view(n,4)
        d['anchor_share']=1-P[:,2]; d['anchor_gain']=offgap[:,2].sigmoid()-P[:,2]
        # Native recipients: orientation always N-write minus T-write. Both states share a query and all non-edge paths.
        row=self.actual.view(n,4); orient=self.orientation.view(n,4)
        nscore=diff+row*(orient>0); tscore=diff-row*(orient<0)
        check('restore_minus_transplant',nscore-tscore,row)
        for j,o in enumerate(ORD):
            d['D'+o]=avg[:,j]; d['baseT'+o]=score[:,j,0]; d['baseN'+o]=score[:,j,1]
            d['negative'+o]=(avg[:,j]<0).double(); d['both_negative'+o]=(score[:,j].max(1).values<0).double()
            d['own'+o]=row[:,j]; check('ownQ',row[:,j],score[:,j,j//2])
            d['restore'+o]=self.rest.view(n,4)[:,j]
            d['restore_other'+o]=d['restore'+o]+row[:,j]*orient[:,j]
            d['S1'+o]=s[:,j,0]; d['S2'+o]=s[:,j,1]; d['gap'+o]=diff[:,j]; d['P2'+o]=P[:,j]
            d['PT'+o]=tscore[:,j].sigmoid(); d['PN'+o]=nscore[:,j].sigmoid(); d['dP'+o]=d['PN'+o]-d['PT'+o]
            d['lost'+o]=((tscore[:,j]>0)&(nscore[:,j]<0)).double(); d['won'+o]=((tscore[:,j]<0)&(nscore[:,j]>0)).double()
            d['sens'+o]=((tscore[:,j]>0)&(tscore[:,j]<1)).double()
            d['ties'+o]=((tscore[:,j]==0)|(nscore[:,j]==0)).double()
        # Fully cross fixed Q, X-base and Y, even though Y-independence of the raw patch is forced.
        allq=self.q.view(n,4,128)
        sq=dot(allq[:,:,None,None,:],k[:,None,:,:,:])+p[:,None]
        for j,o in enumerate(ORD):
            check('crossed_queries_recover_stock',sq[:,j,j],s[:,j]); raw=sq[:,j,:,1]-sq[:,j,:,0]
            e=score[:,j].repeat_interleave(2,1)
            nt=raw+e*(orient>0); tt=raw-e*(orient<0)
            check('XY_log_odds_delta',nt-tt,e)
            for h,rec in enumerate(ORD):
                d['patch_'+o+'_'+rec]=nt[:,h].sigmoid()-tt[:,h].sigmoid()
        for h,Y in enumerate('TN'):
            # Exact symmetric decomposition for changing the entire earlier marker, including its raw label slot.
            q0,q1=allq[:,h],allq[:,h+2]; k0,k1=k[:,h],k[:,h+2]; qm=(q0+q1)/2
            qeff=dot((q1-q0)[:,None],(k1+k0)/2); keff=dot(qm[:,None],k1-k0)
            shift2=dot(qm[:,:64],k1[:,1,:64]-k0[:,1,:64]); shiftW=dot(qm[:,:64],self.avg)
            basechg=(self.kN[:,1]-self.kN[:,0]+self.kT[:,1]-self.kT[:,0])/2
            shiftB=dot(qm[:,:64],basechg); current2=dot(qm[:,64:],k1[:,1,64:]-k0[:,1,64:])
            check('K1_current_only',keff[:,0],dot(qm[:,64:],k1[:,0,64:]-k0[:,0,64:]))
            check('K2_shapley',shiftW+shiftB,shift2); check('K2_halves',keff[:,1],shiftW+shiftB+current2)
            ds=s[:,h+2]-s[:,h]; check('QK_symmetric_split',ds,qeff+keff)
            for name,value in [('ds1',ds[:,0]),('ds2',ds[:,1]),('dgap',ds[:,1]-ds[:,0]),('dP2',P[:,h+2]-P[:,h]),
                    ('q1',qeff[:,0]),('q2',qeff[:,1]),('k1',keff[:,0]),('k2',keff[:,1]),('shift2',shift2),('write2',shiftW),
                    ('base2',shiftB),('current2',current2),('qgap',qeff[:,1]-qeff[:,0]),('kgap',keff[:,1]-keff[:,0])]:
                d[Y+'_'+name]=value
            for j,o in enumerate(ORD):
                delta=sq[:,j,h+2]-sq[:,j,h]
                for name,v in [('s1',delta[:,0]),('s2',delta[:,1]),('gap',delta[:,1]-delta[:,0])]: d[Y+'_'+o+'_'+name]=v
        return d
    def norms(self):
        U,V=self.U[:,0:1],self.U[:,1:2]; t0,t1=equalize(U,V); kt,kn=equalize(self.kT,self.kN)
        check('equal_write_length',mag(t1),mag(t0)); check('equal_key_length',mag(kt),mag(kn))
        def effect(a,b): return dot(self.qm,(K(self.B,b)-K(self.B,a)).mean(1))
        lo,hi=mag(U),mag(V)
        radial=(effect(U,unit(U)*hi)+effect(unit(V)*lo,V))/2
        d={'eqW':effect(t0,t1),'eqK':dot(self.qm,(kn-kt).mean(1)),'radialW':radial,
           'radialK':dot(self.qm,((unit(self.kN)+unit(self.kT))*(mag(self.kN)-mag(self.kT))/2).mean(1))}
        mid=(U+V)/2; eps=mag(V-U)*dirs[None]/2
        check('random_w_length',mag(2*eps),mag(V-U))
        wnull=dot(self.qm[:,None],sum(K(b[:,None],mid+eps)-K(b[:,None],mid-eps) for b in self.B.unbind(1))/2)
        kd=mag(self.dk)[:,:,None,:]*kdirs[None,None,:,:]
        check('random_k_length',mag(kd),mag(self.dk)[:,:,None,:]); knull=dot(self.qm[:,None],kd.mean(1))
        return d,tnull(wnull,knull)
    def nonstops(self):
        # Non-stop last reader, middle write, or all three. Middle-fixed probes use one Y per X (causal).
        i,a,b,r=self.rr,self.a,self.b,self.r; q=self.qs; d={}
        for ch in PROBES:
            u=m.id[ch]; ids=self.ids.clone(); ids[i,r]=u
            base,w,y,_=headtrace(ids)
            check('nonstop_write_same',w[i,b],self.write[i,b]); check('nonstop_base_same',base[i,b],self.base[i,b])
            qh=proj(y[i,r],'pointer.q')[:,:64].reshape(self.n,4,64); qm=unit(qh)*mag(q)
            check('nonstop_length',mag(qm),mag(q))
            vals={'final':dot(qh,self.avg[:,None]),'final_eq':dot(qm,self.avg[:,None])}
            for mode in ['middle','all']:
                z=self.ids.clone(); z[i,b]=u
                if mode=='all': z[i,a]=u; z[i,r]=u
                bb,ww,yy,_=headtrace(z)
                check('nonstop_middle_Y',ww[i,b],ww[i^1,b]); check('nonstop_middle_base_Y',bb[i,b],bb[i^1,b])
                bb=bb[i,b].view(self.n,4,128)[:,::2]; ww=ww[i,b].view(self.n,4,128)[:,::2]
                dk=(K(bb,ww[:,1:])-K(bb,ww[:,:1])).mean(1)
                query=q if mode=='middle' else proj(yy[i,r],'pointer.q')[:,:64].view(self.n,4,64)
                vals[mode]=dot(query,dk[:,None])
            for name,v in vals.items():
                d[name+ch]=v.mean(1); d['abs_'+name+ch]=v.abs().mean(1)
        return d

def tnull(w,k): return t.stack([w,k],1)

def combine(rows):
    assert all(r.keys()==rows[0].keys() for r in rows)
    d={k:t.cat([r[k] for r in rows]) for k in rows[0]}
    assert all(v.ndim==1 and t.isfinite(v).all() for v in d.values()); return d

def anchors(d):
    for name,expected in [('anchor_share','0.56822'),('anchor_gain','0.07957'),('restoreNT','-0.25995')]:
        v=f'{d[name].mean().item():.5f}'; log('D122 NT anchor',name,v,'expected',expected); assert v==expected
    stage('D122 anchor PASS 3/3; no-repeat short NT; stock and zero-head checks active')

def run(name,frames):
    blocks=[]; null=[]; probe=[]; sub=len(frames) if name!='matched' else min(256,len(frames))
    log('\nPANEL',name,'frames',len(frames),'lengths example',frames[0].layout(),'lags X/Y from final stop',len(frames[0].B)+len(frames[0].C)+3,len(frames[0].C)+1)
    for j in range(0,len(frames),16):
        x=Batch(frames[j:j+16]); x.checks(); row=x.primary(); c,rand=x.norms(); row.update(c); blocks.append(row); null.append(rand)
        if j<sub: probe.append(x.nonstops())
    d=combine(blocks); a=combine(probe); rand=t.cat(null)
    if name=='short': anchors(d)
    assert rand.shape==(len(frames),2,128) and t.isfinite(rand).all()
    save(name,frames,d,a); stage(name+' measurement complete')
    return d,a,rand

def save(name,frames,d,a):
    path=Path(name+'.tsv'); ns=len(next(iter(a.values())))
    with path.open('w') as f:
        tab=csv.writer(f,delimiter='\t',lineterminator='\n'); tab.writerow([*Frame._fields,*d,*a])
        for i,row in enumerate(frames): tab.writerow([*row]+[f'{v[i].item():.11f}' for v in d.values()]+[f'{v[i].item():.11f}' if i<ns else '' for v in a.values()])
    log(path,'rows',len(frames),'nonstop subset',ns,'sha256',sha(path))

class CI:
    def __init__(self,n,b=1):
        self.b=b; self.n=n//b; assert n==b*self.n
        inds=t.randint(self.n,(4000,self.n),generator=t.Generator().manual_seed(191127))
        self.res=t.zeros(4000,self.n).scatter_add_(1,inds,t.ones(4000,self.n))/self.n
    def ci(self,x):
        assert x.numel()==self.n*self.b
        v=x.reshape(self.n,self.b).mean(1); p=t.quantile(self.res@v,t.tensor([.025,.975]))
        return v.mean().item(),p[0].item(),p[1].item()
    def fmt(self,x):
        mu,lo,hi=self.ci(x); return f'{mu:+.5f} [{lo:+.5f}, {hi:+.5f}]'

def mean(x): return x.mean().item()
def outmeans(d,keys): return ' '.join(k+'='+f'{mean(d[k]):+.5f}' for k in keys.split())
def passed(b): return 'PASS' if b else 'FAIL'
def report(name,d,a,rand):
    real=(name=='matched'); B=4 if real else 1
    n=len(d['pool']); u=CI(n,B); sub=len(next(iter(a.values()))); g=CI(sub,B)
    fmt=u.fmt; score=u.ci; votes=[]
    log('\n===== REPORT',name,'units',u.n,'frames',n,'nonstop units',g.n,'======')
    log('D: swapped L1H1 write, earlier N minus T, shifted part of slot 2 only. D = raw Δs2 = conditional Δlog odds(2/1). Δs1 = 0.00000 by design.')
    log('Intervals pointwise 95% paired bootstrap, 4000 draws, units', 'matched original quartets' if real else 'lexical frames')
    for key in ['pool','first','agree','conflict','conflict-agree','QXdiff','QYdiff']:
        x=d[key]; log('D',key,fmt(x),f'negative={mean((x<0).double()):.5f}',f'SE={x.view(-1,B).mean(1).std().item()/math.sqrt(u.n):.5f}')
    allneg=[]; inside=[]; agreebelow=[]
    for j,o in enumerate(ORD):
        v=d['D'+o]; p,lo,hi=score(v); t0=d['baseT'+o]; t1=d['baseN'+o]
        allneg.append(p<=-.05 and hi<0 and mean(t0)<0 and mean(t1)<0); inside.append(lo>=-.05 and hi<=.05); agreebelow.append(hi<0)
        log('frozen Q',o,'D',fmt(v),'baseT',fmt(t0),'baseN',fmt(t1),outmeans(d,'negative'+o+' both_negative'+o),'gate',passed(allneg[-1]))
        log('  Δpair-share2 N vs T writes for each recipient',outmeans(d,' '.join('patch_'+o+'_'+r for r in ORD)))
    log('Stock: raw scores (including position), gap=s2-s1, P2=conditional share. Own-Q patch comparisons keep recipient words, signs, query, other keys fixed. PT/PN name write donors. lost=slot 2 loses majority, won=slot 2 wins. sens=loss from direct -1 nat vs PT.')
    for o in ORD:
        log('stock',o,outmeans(d,' '.join(k+o for k in ['S1','S2','gap','P2'])))
        log('  shifted head vs zero: own',fmt(d['restore'+o]),'opposite write',fmt(d['restore_other'+o]),'oriented own-base N-T',fmt(d['own'+o]))
        log('  pair PT',f"{mean(d['PT'+o]):.5f}",'PN',f"{mean(d['PN'+o]):.5f}",'dP',fmt(d['dP'+o]),*['%s=%d/%d'%(k,d[k+o].sum(),n) for k in ['lost','won','ties','sens']])
    natural=True
    if real:
        original=CI(u.n); native=[]; obs={}
        log('MATCHED ORIGINALS ONLY. One unedited recipient per XY per quartet and a single edge donor from the same words. N minus T orientation always.')
        for j,o in enumerate(ORD):
            x=d['own'+o][j::4]; native.append(x); natural=natural and original.ci(x)[2]<0
            obs[o]={k:d[k+o][j::4] for k in ['S1','S2','gap','P2','PT','PN','dP','lost','won','sens','restore']}
            log('original',o,'n',len(x),'own Δs2',original.fmt(x),'own dP',original.fmt(obs[o]['dP']),outmeans(obs[o],'S1 S2 gap P2 PT PN restore'),*['%s=%d/%d'%(k,obs[o][k].sum(),len(x)) for k in ['lost','won','sens']])
        log('original balanced pooled own Δs2',original.fmt(sum(native)/4))
        for y in 'TN': log('descriptive across original pages Y='+y,*[k+' '+original.fmt(obs['N'+y][k]-obs['T'+y][k]) for k in ['S1','S2','gap','P2']])
    votes.append(all(allneg) and score(d['first'])[2]<0 and natural)
    conflict_only=all(allneg[1:3]) and inside[0] and inside[3]
    log('P1',passed(votes[-1]),'agreement_both_negative_CI',agreebelow[0] and agreebelow[3],'conflict_only_by_rule',conflict_only,'Q_first_negative_CI',score(d['first'])[2]<0,'originals',natural if real else 'n/a')
    log('WHOLE X change N-T with Y held at indicated marker; NOT a write patch. ds=raw, dgap=relative, dP2=pair share. Mean-endpoint decomposition.')
    for y in 'TN':
        for keys in ['ds1 ds2 dgap dP2','q1 k1 q2 k2 qgap kgap','shift2 write2 base2 current2']:
            log('Y='+y,*[k+' '+fmt(d[y+'_'+k]) for k in keys.split()])
        for o in ORD: log(' Y='+y,'whole fixed Q='+o,outmeans(d,' '.join(y+'_'+o+'_'+k for k in ['s1','s2','gap'])))
    log('LENGTHS',outmeans(d,'write_T_length write_N_length write_delta_length K_T_length K_N_length K_delta_length q_length'))
    v=mean(d['pool']); ok=v<=-.05
    for k in ['eqW','eqK','radialW','radialK']:
        mu,lo,hi=score(d[k]); log('norm',k,fmt(d[k]),'abs_fraction',f'{abs(mu/v):.5f}' if v else 'NA')
        if k.startswith('eq'): ok=ok and hi<0 and abs(mu)>=.5*abs(v)
    for j,space in enumerate(['write','shifted_key']):
        r=rand[:,j].mean(0); q5=t.quantile(r,.05).item(); ok=ok and v<q5
        log('random',space,'128 global length-matched directions',f'min={r.min():+.5f} p05={q5:+.5f} median={t.quantile(r,.5):+.5f} max={r.max():+.5f} at_or_below_observed={int((r<=v).sum())}/128')
    votes.append(ok); log('P2',passed(ok))
    stop=d['pool'][:sub]; abs_stop=sum(d['D'+o][:sub].abs() for o in ORD)/4
    log('NONSTOP stop comparator',g.fmt(stop),'mean abs',f'{mean(abs_stop):.5f}')
    for mode in ['final','final_eq','middle','all']:
        vals=t.stack([a[mode+c] for c in PROBES]); ab=t.stack([a['abs_'+mode+c] for c in PROBES]); pooled=vals.mean(0)
        mc=vals.mean(1).abs().mean().item()
        log(mode,outmeans(a,' '.join(mode+c for c in PROBES)),'mean',g.fmt(pooled),f'mean_abs_character_means={mc:.5f} mean_abs_individual={mean(ab):.5f}','stop-minus-probe',g.fmt(stop-pooled))
        if mode=='final_eq': ok=mean(stop)<=-.05 and abs(mean(stop))>=2*mc and g.ci(stop-pooled)[2]<0
    votes.append(ok); log('P3',passed(ok)); log('PANEL votes',name,*map(passed,votes), 'descriptive only' if name=='long' else 'scored')
    return votes,conflict_only,agreebelow[0] and agreebelow[3]

def main():
    global m,m0,W,DOT,dirs,kdirs
    stage('D191 | Daughter EIM-1 | follow-up to D122 | 2026-12-27 | within-page counterfactuals | pre-temperature raw pointer')
    h=audit('start'); m=load(threads=1); m0=load(threads=1); W=m.W; DOT=m.id['。']
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    assert m.c['heads']==2 and m.c['layers']==2 and m.c['width']==128 and m.c['vocab']==384
    m0.W[H+'.o'].zero_(); assert float(W[H+'.o'].norm())>0
    log('CPU nice',os.nice(0),'threads',t.get_num_threads(),'torch',t.__version__,'stock and memory-only zero-O; no training; width 128 half 64')
    log('Design markers N=⏎ T=~ order TT TN NT NN; P1 size -0.05 nat; P2 retains 0.50, below 5th percentiles; P3 factor 2; agreement-equivalence band ±0.05. Sham and gate tolerance 1e-10.')
    tg=t.Generator().manual_seed(191027); dirs=unit(t.randn(128,128,generator=tg)); kdirs=unit(t.randn(128,64,generator=tg))
    results={}; v={}
    for name in ['short','long','matched']:
        frames=matched() if name=='matched' else fixed(name=='long')
        results[name]=run(name,frames); v[name]=report(name,*results[name])
    for key,e in sorted(ERR.items()): log('CHECK PASS',key,f'max_abs={e:.4e}', 'batches',COUNTS[key])
    log('Stock and zero-O full API checked on',COUNTS['crossed_rows'],'crossed prefixes; worst error across all checks',f'{max(ERR.values()):.4e}')
    p=m.generate('~',80,temperature=.85,seed=20261227); Path('poem.txt').write_text(p)
    log('Stock poem seed 20261227 temperature 0.85',p.replace('\n','⏎'),'sha256',sha('poem.txt'))
    assert audit('end')==h
    log('Tests combined require short and matched, no long-panel vote; each frame and quartet resampled as a unit; non-stops use first 64 selected quartets.')
    passed_both=[x and y for x,y in zip(v['short'][0],v['matched'][0])]; total=sum(passed_both)
    verdict=('SUPPORTED' if total==3 else ('PARTIALLY SUPPORTED' if total else 'REFUTED')) if len(frames)>=256 else 'WITHHOLD real-panel vote'
    log('conflict_only_both',v['short'][1] and v['matched'][1],'both_agreeing_Q_negative_both_panels_CI',v['short'][2] and v['matched'][2])
    log('P1 P2 P3',*map(passed,passed_both)); stage(f'GATES PASS hashes unchanged | D191 {verdict} {total}/3')

if __name__=='__main__':
    with Path('output.txt').open('w') as out: main()
