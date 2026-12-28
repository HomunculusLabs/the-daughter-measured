"""D123. From this run directory: dispatcher/dpy analyze.py
Weights and earlier runs are read-only. No training, no downloads. All outputs local.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, re, math, hashlib, json, gzip, random, time, csv, warnings, copy
from collections import Counter, defaultdict
from typing import NamedTuple
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, load, torch as t
from daughter import rms_norm as norm

WFILE = Path(WDIR)/'model.safetensors'
CFG = Path(WDIR)/'config.json'
D53 = HERE.parent/'20261225-wave7-D53/poems.jsonl.gz'
D75 = HERE.parent/'20261225-burn-D75-v/bare.json'
PINS = {WFILE:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        CFG:'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
        D53:'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf',
        D75:'65beb3fa5bed8000b6cb0a0b5ce54cf524fae7458129f012e011f9c4e81fd81e',
        Path('PREREG.md'):'49581a2b2a63c26f377e8e0b7f839f1db4869c3c69e4027290f8db4ace61e38e'}
S0 = 53000001
MARKS = '~＊。\n？！ ，'
RIBBON = str.maketrans('', '', MARKS)
GRID = (2,3,4,5,6,7,8,9,10,11,12,14,16)
BINS = ('2-4','5-7','8-9','10-11','12-20','comma','multistop')
START = time.monotonic()
ERR = defaultdict(float)
R = 2000

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def log(*args): print(*args,file=LOG,flush=True)
def stage(s):
    msg = f'== {s} elapsed={time.monotonic()-START:.1f}s =='
    log('\n'+msg); print(msg,flush=True)

def gate(s,cond):
    log('GATE',s,'PASS' if cond else 'FAIL')
    if not cond: raise AssertionError(s)

def audit(when):
    pins={p:sha(p) for p in (*PINS,Path('analyze.py'))}
    for p,h in pins.items(): log(when,p.name,'sha256',h)
    gate('pinned inputs '+when,all(pins[p]==h for p,h in PINS.items()))
    return pins

def err(key,delta,limit=1e-8):
    val=float(delta.abs().max()); assert val<limit, (key,val)
    ERR[key]=max(ERR[key],val)

class Site(NamedTuple):
    seed:int
    text:str   # original text through final 。; synthetic sites use ~ for X
    j:int      # index of X
    @property
    def k(self): return len(self.text)-self.j-2
    @property
    def origin(self): return self.text[self.j]
    @property
    def competitor(self): return bool(re.search('。[~\n]',self.text[:self.j-1]))

def archives():
    a=json.loads(D75.read_text()); assert len(a)==2048
    with gzip.open(D53,'rt',encoding='utf8') as f: p=[json.loads(line) for line in f]
    gate('D53 290000 and D75-v 2048 stock shape, alphabet',len(p)==290000 and all(len(x)==81 and x[0]=='~' for x in p+a) and set(''.join(p+a))<=set(m.vocab)-{'＊'})
    for name,src,first in [('D75-v',a,7500001),('D53',p,S0)]:
        indices=[0,len(src)//3,2*len(src)//3,len(src)-1]
        match=sum(m.generate('~',n=80,temperature=.85,seed=first+i)==src[i] for i in indices)
        gate(f'{name} stock generate replay {match}/4 seeds '+','.join(str(first+i) for i in indices),match==4)
    return a,p

def extract(pages):
    # Every decision refers only to text through the candidate end. Look for
    # EVERY 。X; the end of one eligible site can be the cue of another.
    rng=random.Random(123027); eligible=defaultdict(list)
    for i in range(2048,len(pages)):
        s=pages[i]; used=set()
        for match in re.finditer('。[~\n]',s):
            j=match.start()+1; u=s.find('。',j+1,j+22)
            if u<0: continue
            k=u-j-1; v=s[j+1:u]; han=v.translate(RIBBON)
            label=None
            if 2<=k<=20 and len(han)==k:
                label=next(b for b,hi in zip(BINS,(4,7,9,11,20)) if k<=hi)
            elif 12<=k<=20 and v[0] not in MARKS and v[-1] not in MARKS and v.replace('，','').replace(' ','')==han:
                label='comma'
            if label and label not in used:
                eligible[label].append((i,j,u)); used.add(label)
            if 'multistop' in used: continue
            # Earliest eligible end with an intervening bare 。 but no other marks.
            e=s.find('。',max(u+1,j+13),j+22)
            while e>=0:
                gap=s[j+1:e]
                if gap.replace('。','')!=gap.translate(RIBBON): break
                if gap[0]!='。' and gap[-1]!='。':
                    eligible['multistop'].append((i,j,e)); used.add('multistop'); break
                e=s.find('。',e+1,j+22)
    result={}
    for label in BINS:
        opts=eligible[label]; draw=sorted(rng.sample(opts,min(640,len(opts))))
        r=[Site(S0+i,pages[i][:e+1],j) for i,j,e in draw]
        assert len(set(s.seed for s in r))==len(r)
        for x in r:
            g=x.text[x.j+1:-1]; h=g.translate(RIBBON)
            if label=='multistop': assert 12<=x.k<=20 and g!=h and g.replace('。','')==h
            elif label=='comma': assert 12<=x.k<=20 and g!=h and g.replace('，','').replace(' ','')==h
            else:
                lo,hi=map(int,label.split('-')); assert lo<=x.k<=hi and g==h
        result[label]=r
        log('eligibility',label,'poems',len(opts),'selected',len(r),'origin_T',sum(s.origin=='~' for s in r),'origin_N',sum(s.origin=='\n' for s in r),'prior_。X',sum(s.competitor for s in r),'selected_k',dict(sorted(Counter(s.k for s in r).items())))
    return result

def shorten(s,move):
    q,j=s.text,s.j; pre=q[:j-1]+(q[j+1:-4] if move else '')
    z=Site(s.seed,pre+q[j-1:j+1]+q[-4:],len(pre)+1)
    assert z.k==3 and z.origin==s.origin and (not move or (len(z.text)==len(q) and z.text.translate(RIBBON)==q.translate(RIBBON)))
    return z

def sweep_data(pages):
    ribbon=[]
    for i in range(0,2048,2):
        w=pages[i+1].translate(RIBBON)[:24]
        if len(w)==24: ribbon.append((i,pages[i][:8+len(ribbon)%33],w))
        if len(ribbon)==512: break
    data={}
    for mode in 'QM':
        for k in GRID:
            group=[]
            for i,history,w in ribbon:
                pre=history+(w[:-k] if mode=='Q' else w[:8])
                x=Site(S0+i,pre+'。~'+w[-k:]+'。',len(pre)+1)
                assert x.k==k and x.text[-k-1:-1]==w[-k:]
                if mode=='Q': assert x.text[:x.j-1]+x.text[x.j+1:-1]==history+w
                else: assert x.text[:x.j-1]==history+w[:8]
                group.append(x)
            data[mode,k]=group
    gate('Q all words and endpoint fixed, M cue fixed, matched suffix; 512 disjoint page pairs',len(ribbon)==512 and data['Q',16]==data['M',16])
    log('sweep history length 8..40; donor is seed+1. sources',ribbon[0][0]+S0,'to',ribbon[-1][0]+S0,'(history seed); k',GRID)
    return data

# Interleave twins [T,N] for every source in each batch.
def pair(x): return x.reshape(-1,2,*x.shape[1:])
def diff(x): return pair(x)[:,1]-pair(x)[:,0]
def tied(x): return pair(x).mean(1).repeat_interleave(2,dim=0)
def swap(x): return pair(x).flip(1).reshape_as(x)
def inv(x): return (x.square().mean(-1,keepdim=True)+1e-6).rsqrt()
def mlp(x,l): return (norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T

def pack(chunk):
    L=max(len(x.text) for x in chunk); assert L<=128
    ids=[]; loc=[]; ends=[]
    for s in chunk:
        assert s.text[s.j-1]=='。' and s.origin in '~\n' and s.text[-1]=='。' and s.k>=2
        v=m.encode(s.text); assert 1 not in v
        for sign in (T,N):
            ids.append(v[:s.j]+[sign]+v[s.j+1:]+[T]*(L-len(v)))
            loc.append(s.j); ends.append(len(v)-1)
    ids=t.tensor(ids); j=t.tensor(loc); u=t.tensor(ends)
    assert (diff(ids).abs().sum(-1)==abs(N-T)).all() and (ids[t.arange(len(ids)),j]==t.tensor([T,N]).repeat(len(chunk))).all()
    return ids,j,u

class Reader:
    """Double precision, right-padded. Cache only the L1 keys / values needed for final queries."""
    def __init__(self,chunk):
        ids,self.j,self.u=pack(chunk); self.ids=ids
        self.r=t.arange(len(ids)); self.a=(self.r,self.u)
        self.future=t.arange(ids.size(1))[None,:]>self.u[:,None]
        x=m.embed[ids]; y=norm(x); h=[]
        for i in range(2):
            name=f'layers.0.heads.{i}'
            scores=m._scores(y,name,i); a=scores.softmax(-1)
            v=y@W[name+'.v'].T; write=a@v@W[name+'.o'].T
            if i==0:
                self.z=scores[self.a]; self.values=v; self.attn=a[self.a][self.r,self.j]
            h.append(write)
        self.h0,self.h1=h[0][self.a],h[1][self.a]; self.fixed=x[self.a]+self.h1
        x=x+(h[0]+h[1]); m0=mlp(x,0); self.m0=m0[self.a]
        self.cache={}; self.x=x; self.y=m0
    def brake(self,which):
        if which=='on': return self.h0
        z=self.z.clone(); slot=self.r,self.j
        if which=='off': z[slot]=-t.inf
        elif which=='ctrl': z[self.r,self.j-1]=-t.inf
        elif which in (3,16):
            # Align ONLY this slot's position logit; distance from 。 is k+1.
            z[slot]+=W['position.0'][which+1,0]-W['position.0'][self.u,self.j]
        else: raise KeyError(which)
        return (z.softmax(-1)[:,None,:]@self.values).squeeze(1)@W['layers.0.heads.0.o'].T
    def prepare(self,lock):
        y=norm(self.x+(tied(self.y) if lock else self.y)); entries=[]
        for i in range(2):
            n=f'layers.1.heads.{i}'; k=y@W[n+'.k'].T; v=y@W[n+'.v'].T
            old=k[:,:,:64].clone(); k[:,0,:64]=0; k[:,1:,:64]=old[:,:-1]
            # At the query, cache just the half from the predecessor; the other half and V will vary.
            k[self.r,self.u,64:]=0; v[self.a]=0
            entries.append((k.transpose(1,2),v,W[f'position.{i}'][self.u,:y.size(1)]))
        self.cache[lock]=entries
    def heads(self,x,lock):
        if lock not in self.cache: self.prepare(lock)
        y=norm(x); result=[]
        for i,(k,v,pos) in enumerate(self.cache[lock]):
            n=f'layers.1.heads.{i}'; q=y@W[n+'.q'].T
            cur=y@W[n+'.k'][64:].T
            dot=(q[:,None]@k).squeeze(1)
            dot[self.a]+=(cur*q[:,64:]).sum(-1)
            a=(dot/math.sqrt(128)+pos).masked_fill(self.future,-t.inf).softmax(-1)
            err('attention',a.sum(-1)-1); assert not (a*self.future).any()
            u=(a[:,None]@v).squeeze(1)+a[self.a][:,None]*(y@W[n+'.v'].T)
            result.append(u@W[n+'.o'].T)
        return result
    def pre1(self,b,lock='none'):
        h0=self.brake(b); a=self.fixed+h0
        m0=self.m0 if b=='on' else mlp(a,0)
        if lock in ('all','current'): m0=tied(m0)
        a=a+m0; h10,h11=self.heads(a,lock in ('all','past'))
        return a+h10,h11,dict(L0H0=h0,L0H1=self.h1,M0=m0,L1H0=h10,L1H1=h11)
    def logits(self,x): return norm(x)@m.unembed.T+W['bias'][self.u]
    def F(self,x): return (norm(x)@direction)+bias_gap[self.u]
    def run(self,depth=0,verify=False):
        # depth 0: anchor; 1: panel; 2: causal endpoints.
        out={}; r=self.r; j=self.j
        def put(name,x):
            assert x.ndim==1 and len(x)==len(j)//2
            out[name]=x
        for i,c in enumerate('TN'): put('Bweight_'+c,pair(self.attn)[:,i])
        for b in (['on'] if depth==0 else ['on','off'] if depth==1 else ['on','off','ctrl',3,16]):
            pr,h,parts=self.pre1(b)
            bl={'on':'1','off':'0','ctrl':'ctrl',3:'near',16:'far'}[b]
            for enabled in ([1,0] if b in ('on','off') else [1]):
                tag=bl+str(enabled); x=pr+h if enabled else pr
                last=mlp(x,1); y=x+last; f=self.F(y); g=diff(f); put('G'+tag,g)
                if verify and enabled==1 or (verify and b in ('on','off')):
                    self.check_floor(b,enabled,y)
                if b in ('on','off'):
                    z=self.logits(y); ref=t.logsumexp(z[:,HAN],1); ref2=z[:,HAN].mean(1)
                    err('F',f-(z[:,N]-z[:,T]))
                    for c,idx in [('N',N),('T',T)]:
                        put('R'+c+tag,diff(z[:,idx]-ref))
                        if tag=='11':
                            put('Rg'+c,diff(z[:,idx]-ref2))
                            for a,inp in enumerate('TN'):
                                put('P'+c+'_at'+inp,pair(z.softmax(1)[:,idx])[:,a])
                    err('reference',g-out['RN'+tag]+out['RT'+tag])
                    if enabled:
                        for a,inp in enumerate('TN'):
                            put('F'+bl+'_at'+inp,pair(f)[:,a])
                    if tag=='11':
                        # Product rule: d(F)=mean(inv)*d(raw margin)+mean(raw)*d(inv).
                        div=inv(y).flatten(); av=pair(div).mean(1)
                        terms={**parts,'M1':last}; proj=[]
                        for name,vec in terms.items():
                            w=av*diff(vec@direction); put('pr_'+name,w); proj.append(w)
                        dn=pair(y@direction).mean(1)*diff(div); put('pr_norm',dn)
                        err('product',sum(proj)+dn-g); err('geometric',g-out['RgN']+out['RgT'])
        if depth:
            a,c,d,u=[out['G'+key] for key in ('11','01','10','00')]
            for key,v in {'B':a-c,'H':a-d,'I':a-c-d+u,'Bavg':(a-c+d-u)/2,'Havg':(a-d+c-u)/2,
                           'B_T':out['F0_atT']-out['F1_atT'],'B_N':out['F1_atN']-out['F0_atN']}.items(): put(key,v)
            err('B arms',out['B_T']+out['B_N']-out['B']); err('2x2',out['Bavg']+out['Havg']+u-a)
        if depth==2:
            # Tie the *write*, not its inputs, across twins. Mean is recomputed within condition.
            for b,bb in [('on','1'),('off','0')]:
                for lock in ('none','all','past','current'):
                    pr,h,parts=self.pre1(b,lock)
                    for on in ([1,0] if lock in ('none','all') else [1]):
                        tag=bb+str(on); x=pr+h if on else pr; last=mlp(x,1)
                        g=diff(self.F(x+last))
                        if lock in ('none','all'):
                            bit='1' if lock=='none' else '0'
                            put('M'+tag+'_'+bit+'1',g)
                            put('M'+tag+'_'+bit+'0',diff(self.F(x+tied(last))))
                            if bit=='1': err('tie open',g-out['G'+tag])
                        else: put(lock+tag,g)
                        if b=='on' and on and lock in ('none','past'):
                            # Paired transplants into T and N recipients; not head subtraction.
                            xs=pr+swap(h)
                            for end,m1 in [('live',mlp(xs,1)),('freeze',last)]:
                                put('paste_'+lock+'_'+end,(g-diff(self.F(xs+m1)))/2)
            for tag in ('11','01','10','00'):
                a,c,d,u=[out['M'+tag+'_'+s] for s in ('11','01','10','00')]
                put('mint'+tag,a-c-d+u)
                if tag=='11': put('m0int',a-out['past11']-out['current11']+c)
            put('ctrlB',out['G11']-out['Gctrl1'])
        res={k:v.clone() for k,v in out.items()}
        assert all(t.isfinite(x).all() for x in res.values())
        return res
    def check_floor(self,b,h,y):
        # Slow reference: unpadded, stock code, global zero-O for H, override only requested score.
        # Subtract position copy probability from the pushed-through stock distribution.
        model=m if h else mh
        for row in range(len(self.ids)):
            e=int(self.u[row]); j=int(self.j[row]); ids=self.ids[row:row+1,:e+1]
            def score(x,name,index):
                z=original(x,name,index)
                if name=='layers.0.heads.0':
                    if b=='off': z[0,e,j]=-t.inf
                    elif b=='ctrl': z[0,e,j-1]=-t.inf
                    elif b in (3,16): z[0,e,j]+=W['position.0'][e,e-b-1]-W['position.0'][e,j] if e>=b+1 else W['position.0'][b+1,0]-W['position.0'][e,j]
                return z
            cache={}; original=model._scores
            try:
                model._scores=score
                p=model.forward(ids,cache)[0,e].exp()
            finally: model._scores=original
            c=cache['copy'][0,e]; v=p.scatter_add(0,ids[0],-c)/(1-c.sum())
            err('stock floor '+str(b)+' H'+str(h),v-self.logits(y)[row].softmax(0),1e-9)
            err('stock sign '+str(b)+' H'+str(h),v[N].log()-v[T].log()-self.F(y)[row])

class Panel:
    def __init__(self,name,sites,depth,save=True):
        self.name=name; self.s=sites
        order=sorted(range(len(sites)),key=lambda i:len(sites[i].text))
        unsort=t.argsort(t.tensor(order)); collect=defaultdict(list)
        for i in range(0,len(sites),32):
            batch=[sites[q] for q in order[i:i+32]]
            y=Reader(batch).run(depth)
            for k,v in y.items(): collect[k].append(v)
        self.d={k:t.cat(v)[unsort] for k,v in collect.items()}
        self.ids=[s.seed for s in sites]; assert len(self.ids)==len(set(self.ids))
        if save:
            records=[]
            for i,site in enumerate(sites):
                records.append(dict(panel=name,seed=site.seed,j=site.j,k=site.k,end=len(site.text)-1,
                        origin=site.origin if name.startswith('natural') else '-',prior=int(site.competitor),
                        **{k:round(float(v[i]),10) for k,v in self.d.items()}))
            for row in records: DATA.write(json.dumps(row,separators=(',',':'))+'\n')
    def __len__(self): return len(self.s)
    def __getitem__(self,key): return self.d[key]

class Boot:
    # union-of-sources bootstrap for two samples. Each panel occurs once per source present.
    def __init__(self,*groups):
        ids=sorted(set().union(*(g.ids for g in groups))); ix={s:i for i,s in enumerate(ids)}; n=len(ids)
        gen=t.Generator().manual_seed(123027+n)
        draw=t.randint(n,(R,n),generator=gen)
        weights=t.zeros((R,n)).scatter_add_(1,draw,t.ones((R,n)))
        self.w={}
        for g in groups:
            w=weights[:,[ix[i] for i in g.ids]]
            assert (w.sum(1)>0).all()
            self.w[g]=w/w.sum(1,keepdim=True)
    def ci(self,g,x,other=None,y=None):
        x=g[x] if isinstance(x,str) else x
        a=float(x.mean()); b=self.w[g]@x
        if other is not None:
            y=other[y] if isinstance(y,str) else y
            a-=float(y.mean()); b-=self.w[other]@y
        lo,hi=t.quantile(b,t.tensor([.025,.975])).tolist()
        return a,lo,hi

def f(x):return f'{float(x):+.5f}'
def fmt(a):return f'{f(a[0])} [{f(a[1])},{f(a[2])}]'
def means(d,keys):return ' '.join(k+'='+f(d[k].mean()) for k in keys)
def dump(g):
    bt=Boot(g); ci=lambda x:bt.ci(g,x)
    log(g.name,'n='+str(len(g)),'G='+fmt(ci('G11')),'positive='+str(int((g['G11']>0).sum())),'frac=%.5f'%float((g['G11']>0).double().mean()),means(g,('RN11','RT11','RgN','RgT','G01','G10','G00','B','H','I')))
    log(g.name,means(g,('PN_atT','PT_atT','PN_atN','PT_atN','F1_atT','F1_atN','Bweight_T','Bweight_N')))
    if 'ctrlB' in g.d:
        log(g.name,'effects',' '.join(k+'='+fmt(ci(k)) for k in ('B','H','I','ctrlB','B_T','B_N','RN11','RT11')))
        log(g.name,'factor',means(g,('Bavg','Havg','Gnear1','Gfar1','Gctrl1','RN01','RT01','RN10','RT10','RN00','RT00')))
        log(g.name,'projection',means(g,('pr_L0H0','pr_L0H1','pr_M0','pr_L1H0','pr_L1H1','pr_M1','pr_norm')))
        for tag in ('11','01','10','00'):
            log(g.name,'BH='+tag,means(g,['M'+tag+'_'+s for s in ('00','10','01','11')]+['mint'+tag]))
        log(g.name,means(g,('past11','current11','m0int','paste_none_live','paste_none_freeze','paste_past_live','paste_past_freeze')))
    return ci('G11')

def strata(g):
    for label,fn in [('originT',lambda s:s.origin=='~'),('originN',lambda s:s.origin=='\n'),('no_prior',lambda s:not s.competitor),('prior',lambda s:s.competitor)]:
        ids=[i for i,s in enumerate(g.s) if fn(s)]
        if ids: log(g.name,label,'n',len(ids),'G',f(g['G11'][ids].mean()),'RN',f(g['RN11'][ids].mean()),'RT',f(g['RT11'][ids].mean()))
    for k in sorted(set(s.k for s in g.s)):
        ids=[i for i,s in enumerate(g.s) if s.k==k]
        log(g.name,'k',k,'n',len(ids),'G',f(g['G11'][ids].mean()),'sd',f(g['G11'][ids].std()) if len(ids)>1 else 'na')

def compare(name,lo,hi):
    same=lo.ids==hi.ids; bt=Boot(lo,hi)
    def ci(key): return bt.ci(hi,key,lo,key)
    def fn(v): return bt.ci(hi,v(hi),lo,v(lo))
    log('CHANGE',name,'shared providers',len(set(lo.ids)&set(hi.ids)),'rise='+fmt(ci('G11')))
    if same:
        pos=(lo['G11']<0)&(hi['G11']>0)
        log('paired',name,'short_negative_long_positive',int(pos.sum()),'of',len(lo),'fraction=%.5f'%float(pos.double().mean()),'rose',int((hi['G11']>lo['G11']).sum()))
    log(name,'R changes',' '.join(k+'='+fmt(ci(k)) for k in ('RN11','RT11','RgN','RgT')))
    half=fn(lambda g:-g['RT11']-.5*g['G11']); alt=fn(lambda g:-g['RgT']-.5*g['G11'])
    delta=ci('G11')[0]; ratio=-ci('RT11')[0]/delta if delta else math.nan
    log(name,'T-majority margin',fmt(half),'geometric margin',fmt(alt),'T signed share',f(ratio))
    log(name,'factor rises',' '.join(k+'='+fmt(ci(k)) for k in ('G01','G10','G00','B','H','I','B_T','B_N','Bavg','Havg')))
    if 'ctrlB' not in lo.d or 'ctrlB' not in hi.d:return
    halfB=fn(lambda g:g['B']-.5*g['G11']); winB=fn(lambda g:g['B']-g['ctrlB'])
    log(name,'B half margin',fmt(halfB),'vs X-1 margin',fmt(winB),'B signed share',f(ci('B')[0]/delta) if delta else 'na','ctrl rise',fmt(ci('Gctrl1')))
    log(name,'position clamp rises near',fmt(ci('Gnear1')),'far',fmt(ci('Gfar1')))
    log(name,'joint MLP rises',' '.join(k+'='+fmt(ci(k)) for k in ('M11_00','M11_10','M11_01','M11_11','mint11','past11','current11')))
    log(name,'H pastes',' '.join(k+'='+fmt(ci(k)) for k in ('paste_none_live','paste_none_freeze','paste_past_live','paste_past_freeze')))
    for state in ('00','10','01','11'):
        a=lambda g:g['M11_'+state]; b=lambda g:g['M01_'+state]; h=lambda g:g['M10_'+state]
        log(name,'MLPs='+state,'B rise',fmt(fn(lambda g:a(g)-b(g))),'H rise',fmt(fn(lambda g:a(g)-h(g))))
    log(name,'projected rise',' '.join(k+'='+f(ci(k)[0]) for k in ('pr_L0H0','pr_L0H1','pr_M0','pr_L1H0','pr_L1H1','pr_M1','pr_norm')))
    if name=='Q':
        gen=t.Generator().manual_seed(123998)
        signs=2*t.randint(2,(R,len(lo)),generator=gen).double()-1
        paired=t.stack([lo['G11'],hi['G11']],1); z=signs@paired/len(lo)
        null_rise=z[:,1]-z[:,0]
        log('Q orientation control: 2000 random sign flips per paired dataset. absolute rise 95th',f(t.quantile(null_rise.abs(),.95)),'at least observed rise',int((null_rise>=delta).sum()),'meet both endpoint magnitudes',int(((z[:,0]<=paired[:,0].mean())&(z[:,1]>=paired[:,1].mean())).sum()))
        log('Q marginal intervals','B3',fmt(bt.ci(lo,'B')),'H3',fmt(bt.ci(lo,'H')),'H16',fmt(bt.ci(hi,'H')))
        c=(delta>0 and bt.ci(lo,'B')[2]<0 and bt.ci(lo,'H')[1]>0 and bt.ci(hi,'H')[1]>0 and halfB[1]>0 and winB[1]>0)
        d=delta>0 and half[1]>0 and alt[0]>0
        return c,d

def anchor(pages):
    material=[s.translate(RIBBON)[:24] for s in pages[:1024]]
    assert all(len(w)==24 for w in material)
    for k,g,h in [(3,-.31051,-.69063),(5,-.20361,-.55520),(8,-.02100,-.33299),(16,.16311,-.08587)]:
        sites=[Site(7500001+i,'~'+w[:8]+'。~'+w[8:8+k]+'。',10) for i,w in enumerate(material)]
        if k==3: Reader([sites[0],Site(0,'~月。\n明月來。',3),Site(1,'~我。~'+material[1]+'。',3)]).run(2,True)
        a=Panel('anchor',sites,0,False)
        ga,ha=map(lambda key:a[key].mean().item(),('G11','G10'))
        gate(f'D75 k={k} n=1024 G={f(ga)} H-off={f(ha)}',abs(ga-g)<.00001 and abs(ha-h)<.00001)

def main():
    global m,mh,W,HAN,N,T,direction,bias_gap
    t.set_default_dtype(t.float64); t.set_grad_enabled(False)
    log('D123 | The sign reversal before copying | 2026-12-27. Input order T=~, N=⏎. Differences N minus T.')
    log('G=F(N)-F(T); F=z_N-z_T; RY=diff(z_Y-logsumexp Han), Rg uses mean Han logit; G=RN-RT. Natural logs. Pointwise 95% percentile intervals; 2000 whole-source resamples.')
    log('Gbh: b=1 L0H0 X link live, h=1 L1H1 live. 0=cut link / remove write; B=G11-G01 H=G11-G10 I=G11-G01-G10+G00. B_T and B_N sum to B. ctrlB cuts slot X-1 instead.')
    log('Mbh_ab: a=1 MLP0 signal live, b (after underscore)=1 MLP1 live; 0 means twin mean at that site. pr=product projection, not intervention. past/current tie those MLP0 rows only.')
    pins=audit('START'); m=load(threads=1); W=m.W
    mh=copy.copy(m); mh.W=W.copy(); key='layers.1.heads.1.o'; mh.W[key]=t.zeros_like(W[key])
    log('device',m.embed.device,'dtype',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
    T,N=m.encode('~\n'); HAN=t.tensor([ch not in MARKS for ch in m.vocab]); direction=m.unembed[N]-m.unembed[T]; bias_gap=W['bias'][:,N]-W['bias'][:,T]
    gate(f'CPU double 1 thread and Han lexical reference n={int(HAN.sum())}',t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and all(bool(a)==('\u3400'<=c<='\u9fff') for a,c in zip(HAN,m.vocab)))
    stage('INPUTS | stock archive replay')
    a,p=archives()
    stage('D75 anchor + stock / edited checks'); anchor(a)
    stage('NATURAL D53 stock 0.85 seed base 53000001 | exclude first 2048')
    lines=extract(p); sweeps=sweep_data(p); del p
    natural={}; bounds={}
    for label,sites in lines.items():
        if not sites: continue
        if label in ('2-4','12-20'): Reader([sites[0],sites[len(sites)//2],sites[-1]]).run(2,True)
        natural[label]=g=Panel('natural_'+label,sites,2 if label in ('2-4','12-20') else 1)
        bounds[label]=dump(g); strata(g)
    ok='2-4' in bounds and '12-20' in bounds and min(len(natural[x]) for x in ('2-4','12-20'))>=40
    A=(bounds['2-4'][2]<0 and bounds['12-20'][1]>0) if ok else None
    if ok: compare('natural',natural['2-4'],natural['12-20'])
    if '12-20' in natural:
        for move in (False,True):
            name='moveX' if move else 'truncate'
            g=Panel(name,[shorten(x,move) for x in natural['12-20'].s],1)
            dump(g); compare(name,g,natural['12-20'])
    stage('SWEEPS | Q fixed query, M fixed marker')
    B=True; panels={}
    for mode in 'QM':
        vals={}
        for k in GRID:
            if mode=='M' and k==16:
                g=panels['Q',16]; log('M16 is byte-identical to Q16; reuse Q16 (not an additional sample)')
                vals[k]=vals_Q[16]
            else:
                g=Panel(mode+str(k),sweeps[mode,k],2 if k in (3,16) else 1)
                vals[k]=dump(g)
            panels[mode,k]=g
        if mode=='Q': vals_Q=vals
        log(mode,'first positive tested mean',next((k for k in GRID if vals[k][0]>0),'none'),'min H point estimate',f(min(panels[mode,k]['H'].mean() for k in GRID)))
        ok=vals[3][2]<0 and vals[16][1]>0
        log(mode,'endpoint sign bars',ok); B=B and ok
        result=compare(mode,panels[mode,3],panels[mode,16])
        if mode=='Q': C,D=result
    stage('GATES & VERDICT')
    for k,v in sorted(ERR.items()):log('max abs error',k,'%.3e'%v)
    log('max abs probability error %.3e'%max(v for k,v in ERR.items() if k.startswith('stock floor')),'max abs all errors %.3e'%max(ERR.values()))
    gate('predefined stock / intervention / projection / factorization tolerances',max(ERR.values())<1e-8)
    poem=m.generate('~',80,temperature=.85,seed=20261227); Path('poem.txt').write_text(poem)
    log('stock ritual seed 20261227',poem.replace('\n','⏎').replace(' ','␣'))
    gate('all source, prereg, code, weight hashes unchanged',audit('END')==pins)
    won=sum(x is True for x in (A,B,C,D)); verdict='SUPPORTED' if won==4 else 'PARTIALLY SUPPORTED' if won else 'REFUTED'
    log('D123 A natural',A,'B balanced',B,'C brake',C,'D tilde majority',D,'=>',verdict,f'{won}/4','(None = unresolved)')
    stage('D123 COMPLETE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as LOG,gzip.open('pairs.jsonl.gz','wt',encoding='utf8',compresslevel=2) as DATA:
        main()
