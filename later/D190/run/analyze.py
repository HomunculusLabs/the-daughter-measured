"""D190. From this directory only: dispatcher/dpy analyze.py
All interventions on activations. The archive, model, weights and other runs are read only.
"""
import sys
sys.dont_write_bytecode = True
import gzip, hashlib, json, math, os, random, re, time, warnings
from collections import defaultdict, Counter
from pathlib import Path
from typing import NamedTuple
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd()
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import WDIR, ROOT, load, torch as t
from daughter import rms_norm as norm

ARCH=HERE.parent/'20261225-wave7-D53/poems.jsonl.gz'
PINS={Path(WDIR)/'model.safetensors':'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      Path(WDIR)/'config.json':'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
      Path(ROOT)/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
      HERE.parents[1]/'tools/common.py':'99b8ab5645c1c93a8c4d10b030f6e2fb8fce088603328debcd12e6d91d8e6cc5',
      ARCH:'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf',
      Path('PREREG.md'):'a321eb4d0c66f4bc22ce0e3e9a6985f9c5ca3c2e133afb114d2d12d6ceb2ce7d'}
START=time.monotonic(); SEED=53000001; BOOT=2000
MARK='。？！'; XX='~\n'; PQ=[p+q for p in MARK for q in MARK]; DD=PQ[0]
GRID=(3,6,8,10,11,12,13,14,16)
BANDS=('short','long'); HANS=re.compile(r'[\u3400-\u9fff]')
EDITS=('live','cut','ctrl','K','U','KU','Ucut','mass','Kall')
FIELDS=('G','RN','RT','aT','aN','LtT','LnT','LtN','LnN','ptT','pnT','ptN','pnN')
# In L and p the lowercase letter is the OUTPUT, the uppercase one the INPUT X.
ERR=defaultdict(float); CHECKS=Counter()

def log(*a):print(*a,file=OUT,flush=True)
def stage(*a):
    s='== '+' '.join(map(str,a))+f' ({time.monotonic()-START:.1f}s) =='
    log('\n'+s); print(s,flush=True)
def gate(ok,*a):
    log('PASS' if ok else 'FAIL',*a)
    if not ok: raise AssertionError(a)
def near(key,delta,limit=1e-8):
    x=float(delta.abs().max()); assert x<limit,(key,x); ERR[key]=max(ERR[key],x)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def audit(label):
    dig={p:sha(p) for p in (*PINS,Path('analyze.py'))}
    for p,h in dig.items():log(label,p.name,'sha256',h)
    gate(all(dig[p]==a for p,a in PINS.items()),'pinned inputs',label)
    return dig

def fm(x):return f'{float(x):+.5f}'
def avg(x):return fm(x.mean())
class Boot:
    def __init__(self,n):
        self.n=n; g=t.Generator().manual_seed(190027+n)
        ix=t.randint(n,(BOOT,n),generator=g)
        self.w=t.zeros((BOOT,n)).scatter_add_(1,ix,t.ones((BOOT,n)))/n
    def ci(self,x):
        assert x.shape==(self.n,)
        l,h=t.quantile(self.w@x,t.tensor([.025,.975])).tolist()
        return (float(x.mean()),l,h)
    def text(self,x):
        if self.n<40:return avg(x)+'[sparse]'
        a,b,c=self.ci(x); return fm(a)+' ['+fm(b)+', '+fm(c)+']'
    def passpos(self,*xs):return all(self.ci(x)[1]>0 for x in xs)

class Site(NamedTuple):
    i:int     # zero-based archive index (history; donor = i+1 for controlled)
    j:int     # X
    text:str  # through Q, no future
    @property
    def e(self):return len(self.text)-1
    @property
    def k(self):return self.e-self.j-1
    @property
    def x(self):return self.text[self.j]
    @property
    def pq(self):return self.text[self.j-1]+self.text[-1]
    @property
    def key(self):return (self.i+SEED,self.j,self.e)
    @property
    def match(self):return (self.k,self.e,self.x)

def archive():
    with gzip.open(ARCH,'rt',encoding='utf8') as f: pages=[json.loads(s) for s in f]
    gate(len(pages)==290000 and all(len(s)==81 and s.startswith('~') for s in pages) and set(''.join(pages))<=set(m.vocab)-{'＊'},'D53 290000 pages x 81, known alphabet')
    checks=[0,2048,4096,len(pages)-1]
    for i in checks:
        gate(m.generate('~',80,temperature=.85,seed=i+SEED)==pages[i],'D53 archived stock replay seed',i+SEED)
    return pages

def ribbons(pages,begin,n):
    out=[]
    for i in range(begin,begin+2048,2):
        w=''.join(HANS.findall(pages[i+1]))[:24]
        if len(w)==24:out.append((i,pages[i][:8+len(out)%33],w))
        if len(out)==n:break
    gate(len(out)==n and len({i for i,_,_ in out})==n,'adjacent disjoint pairs n',n,'history seeds',out[0][0]+SEED,'through',out[-1][0]+SEED,'donor seed = history seed + 1')
    return out

def construct(src,k):
    v=[]
    for i,h,w in src:
        s=Site(i,len(h)+len(w)-k+1,h+w[:-k]+'。~'+w[-k:]+'。')
        assert s.k==k and s.text[:s.j-1]+s.text[s.j+1:-1]==h+w and s.e==len(h)+26
        v.append(s)
    return v

def natural(pages):
    # Lookahead: the end punctuation of one match may start the next one.
    rg=re.compile(r'(?=([。？！])([~\n])([\u3400-\u9fff]{2,4}|[\u3400-\u9fff]{12,20})([。？！]))')
    pools=defaultdict(list); base=defaultdict(list); rng=random.Random(190027)
    for i in range(4096,len(pages)):
        seen=set(); s=pages[i]
        for a in rg.finditer(s):
            b='short' if len(a[3])<=4 else 'long'; pair=a[1]+a[4]
            if (b,pair) in seen:continue
            z=Site(i,a.start(2),s[:a.end(4)])
            assert z.pq==pair and z.k==len(a[3]) and z.x==a[2]
            pools[b,pair].append(z); seen.add((b,pair))
            if b not in seen:base[b].append(z);seen.add(b)
    def sample(opts):return sorted(rng.sample(opts,min(len(opts),192)))
    fact={b:sample(base[b]) for b in BANDS}
    obs={(b,pq):sample(pools[b,pq]) for b in BANDS for pq in PQ}
    matches={}
    for b in BANDS:
        log('natural background',b,'eligible',len(base[b]),'selected',len(fact[b]),'observed PQ',dict(Counter(x.pq for x in fact[b])),'original T',sum(x.x=='~' for x in fact[b]),'k',dict(sorted(Counter(x.k for x in fact[b]).items())))
        for pq in PQ:
            opts=pools[b,pq]; sub=obs[b,pq]; t0=sum(x.x=='~' for x in opts); t1=sum(x.x=='~' for x in sub)
            log('natural cell',b,pq,'eligible',len(opts),'T',t0,'N',len(opts)-t0,'draw',len(sub),'T',t1,'N',len(sub)-t1)
            if pq==DD:continue
            # Exact X, k, e, hence also j. No repeated poems on either side within this comparison.
            bins=defaultdict(list); ctrl=pools[b,DD].copy(); rng.shuffle(ctrl)
            for u in ctrl:bins[u.match].append(u)
            candidates=opts.copy();rng.shuffle(candidates); used=set(); pairs=[]
            for u in candidates:
                if u.i in used:continue
                pool=bins[u.match]
                while pool and pool[-1].i in used:pool.pop()
                if not pool:continue
                at=-1 if pool[-1].i!=u.i else -2
                if len(pool)<-at:continue
                v=pool.pop(at); assert u.match==v.match and v.i!=u.i
                pairs.append((u,v));used.update([u.i,v.i])
                if len(pairs)==192:break
            assert len(used)==2*len(pairs)
            matches[b,pq]=pairs
    z=sorted(set(a for cells in obs.values() for a in cells)|set(a for pairs in matches.values() for pair in pairs for a in pair))
    with gzip.open('natural.json.gz','wt',encoding='utf8',compresslevel=3) as f:
        json.dump({'full':{b:[s.key for s in cell] for b,cell in fact.items()},
                   'observed':{b+pq:[s.key for s in cell] for (b,pq),cell in obs.items()},
                   'matched':{b+pq:[[u.key,v.key] for u,v in ps] for (b,pq),ps in matches.items()}},f,ensure_ascii=False)
    return fact,obs,matches,z

# Layer zero: its Q,K,V are lookups from rms-normalized embeddings. ptab is indexed by
# [query token, predecessor token] and xtab by [query token, current token at key].
def make_tables():
    global H, TABLE, pp, xx, WIDTH, HALF, SCALE, m, W, HAN, DOT, TN
    m=load(threads=1);W=m.W;WIDTH=m.c['width'];HALF=WIDTH//2;SCALE=math.sqrt(WIDTH)
    DOT=m.id['。']; TN=m.encode(XX); HAN=[i for i,c in enumerate(m.vocab) if HANS.fullmatch(c)]
    gate(len(HAN)==376 and len(m.vocab)==384 and WIDTH==128 and HALF==64 and m.c['layers']==2 and m.c['heads']==2,'Han',len(HAN),'vocabulary 384; 2 layers; 2 heads; key half 64')
    gate(t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu','cpu threads',t.get_num_threads(),'dtype',m.embed.dtype,'torch',t.__version__,'nice',os.nice(0))
    H=norm(m.embed);TABLE=[]
    for i in (0,1):
        n='layers.0.heads.'+str(i)
        q=H@W[n+'.q'].T; k=H@W[n+'.k'].T
        ptab=q[:,:HALF]@k[:,:HALF].T/SCALE
        xtab=q[:,HALF:]@k[:,HALF:].T/SCALE
        vo=H@W[n+'.v'].T@W[n+'.o'].T
        TABLE.append((ptab,xtab,vo))
    pp,xx,_=TABLE[0]

def score_table():
    log('L0H0 content nats: PQ, predecessor contribution, local T/N, totals T/N (add position for actual logit); donor K shift at fixed Q')
    for p,q in PQ:
        a,b=m.encode(p+q); f=pp[b,a]; g,h=xx[b,TN]
        log('content',p+q,'prev',fm(f),'local',fm(g),fm(h),'total',fm(f+g),fm(f+h),'K shift',fm(pp[b,DOT]-f))
    log('position.0 by k (lag k+1)',' '.join(str(k)+':'+fm(W['position.0'][k+1,0]) for k in GRID))

def mlp(x,l):
    return (norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T

def past_scores(ids,i):
    b,d=ids.shape; a,c,_=TABLE[i]; q=ids[:,:,None]
    out=c[q,ids[:,None,:]]+W['position.'+str(i)][:d,:d]
    out[:,:,1:]+=a[q,ids[:,None,:-1]]
    return out.masked_fill(t.ones((d,d),dtype=t.bool).triu(1),-t.inf)

def last_scores(ids,e,q):
    d=ids.shape[1]; s=xx[q[:,None],ids]+W['position.0'][e,:d]
    s[:,1:]+=pp[q[:,None],ids[:,:-1]]
    return s.masked_fill(t.arange(d)[None,:]>e[:,None],-t.inf)

def end_logits(pre,final,e):
    # pre is [page,time,width] BEFORE MLP0. final is [page,edit,width] at Q.
    # Computing just the last row of layer one: pool normalized states before V,O,
    # apply the two halves of K to the query to save projecting all the past keys.
    r=t.arange(len(e)); past=norm(pre+mlp(pre,0));past[r,e]=0
    x=final+mlp(final,0);y=norm(x); heads=[]; d=past.shape[1]
    for i in (0,1):
        n='layers.1.heads.'+str(i);q=y@W[n+'.q'].T
        z0=q[:,:,:HALF]@W[n+'.k'][:HALF]; z1=q[:,:,HALF:]@W[n+'.k'][HALF:]
        dot=z1@past.transpose(1,2)
        dot[:,:,1:]+=z0@past[:,:-1].transpose(1,2)
        dot[r,:,e]+=(z1*y).sum(-1)
        a=(dot/SCALE+W['position.'+str(i)][e,:d][:,None,:]).masked_fill(t.arange(d)[None,None,:]>e[:,None,None],-t.inf).softmax(-1)
        near('layer1 attention',a.sum(-1)-1)
        pooled=a@past+a[r,:,e].unsqueeze(-1)*y
        heads.append(pooled@W[n+'.v'].T@W[n+'.o'].T)
    x=x+heads[0]+heads[1];return norm(x+mlp(x,1))@m.unembed.T+W['bias'][e][:,None,:]

def reader(ids,j,e,rich=True,check=False):
    # Interleaving is T,N within each otherwise-identical page. No pointer is evaluated.
    r=t.arange(len(ids)); slot=(r,j); q=ids[r,e]; p=ids[r,j-1]; fixed=t.full_like(q,DOT)
    z=past_scores(ids,0); z1=past_scores(ids,1); v=TABLE[0][2][ids]
    bg=m.embed[ids]+z1.softmax(-1)@TABLE[1][2][ids]
    base=bg+z.softmax(-1)@v
    live=z[r,e]; cut=live.clone();cut[slot]=-t.inf
    raw=[live,cut]
    if rich:
        near('content + position',live[slot]-(pp[q,p]+xx[q,ids[slot]]+W['position.0'][e,j]))
        ctrl=live.clone(); ctrl[r,j-1]=-t.inf
        K=live.clone(); K[slot]+=pp[q,DOT]-pp[q,p]
        U=last_scores(ids,e,fixed); KU=U.clone(); KU[slot]+=pp[DOT,DOT]-pp[DOT,p]
        Ucut=U.clone();Ucut[slot]=-t.inf
        raw.extend([ctrl,K,U,KU,Ucut])
        # Full donor for normalized-mass transfer: Q is the donor token even in the self key.
        donor=ids.clone();donor[r,j-1]=DOT;donor[r,e]=DOT
        tgt=last_scores(donor,e,fixed).softmax(-1)[slot]
    a=t.stack(raw,1).softmax(-1)
    if rich:
        # Recipient's conditional weights given not-X, scaled by donor's non-X mass.
        paste=a[:,1]*(1-tgt)[:,None];paste[slot]=tgt
        a=t.cat((a,paste[:,None,:]),dim=1)
    near('layer0 attention',a.sum(-1)-1)
    assert not a[:,1][slot].any() and not (a*(t.arange(ids.size(1))[None,None,:]>e[:,None,None])).any()
    final=bg[r,e,None,:]+a@v
    near('live final pre',final[:,0]-base[r,e])
    out=end_logits(base,final,e)
    if rich:
        # Kall: only the first half of the key at X is changed, for every row where visible.
        zk=z.clone(); zk[r,:,j]+=pp[ids,DOT]-pp[ids,p[:,None]]
        bk=bg+zk.softmax(-1)@v
        near('K vs Kall final layer0',bk[r,e]-final[:,3])
        out=t.cat((out,end_logits(bk,bk[r,e,None,:],e)),1)
        a=t.cat((a,a[:,3:4]),1)
        for cond,col in [(p==DOT,3),(q==DOT,4),((q==DOT)&(p==DOT),5),((q==DOT)&(p==DOT),7),(p==DOT,8)]:
            if cond.any():near('self donor '+EDITS[col],out[cond,col]-out[cond,0])
        if check:
            sham=live.clone();sham[slot]+=pp[q,p]-pp[q,p]
            near('sham K',sham.softmax(1)-a[:,0])
            near('sham U',last_scores(ids,e,q).softmax(-1)-a[:,0])
            for i in range(len(ids)):
                reference(ids[i,:int(e[i])+1][None,:],int(j[i]),out[i],a[i,:,:int(e[i])+1])
    y=out[:,:,TN]; L=y-t.logsumexp(out[:,:,HAN],-1,keepdim=True)
    prob=out.softmax(-1)[:,:,TN]
    lt,ln=L[0::2],L[1::2]; rt,rn=(ln-lt).unbind(-1)
    g=(y[1::2,:,1]-y[1::2,:,0])-(y[0::2,:,1]-y[0::2,:,0]);near('G=RN-RT',g-rn+rt)
    w=a[r,:,j]; vals=t.stack((g,rn,rt,w[0::2],w[1::2],*lt.unbind(-1),*ln.unbind(-1),*prob[0::2].unbind(-1),*prob[1::2].unbind(-1)),-1)
    assert t.isfinite(vals).all() and vals.size(-1)==len(FIELDS)
    return vals

def reference(ids,j,out,attn):
    # Independent unpadded stock evaluation: explicitly build shifted K and replace coordinates.
    # Use stock forward's joint softmax with all pointer logits at -inf. For baseline ALSO
    # subtract scattered copy mass from a genuine stock run, then normalize.
    e=ids.shape[1]-1; orig=m._scores; name='layers.0.heads.0'
    donor=ids.clone();donor[:,j-1]=DOT;donor[:,-1]=DOT
    h=norm(m.embed[donor]);dq=h@W[name+'.q'].T;dk=h@W[name+'.k'].T
    want=orig(h,name,0)[0,e].softmax(-1)[j]
    cache={}; stock=m.forward(ids,cache)[0,e].exp(); ptr=cache['copy'][0,e]
    stock.scatter_add_(0,ids[0],-ptr); stock/=stock.sum()
    near('stock minus copy',stock-out[0].softmax(-1),1e-9)
    for ix,kind in enumerate(EDITS):
        def scores(x,n,i):
            if n=='pointer':return t.full((1,e+1,e+1),-t.inf)
            if n!=name:return orig(x,n,i)
            z=orig(x,n,i); q=x@W[n+'.q'].T; k=x@W[n+'.k'].T
            k[:,1:,:HALF]=k[:,:-1,:HALF].clone();k[:,0,:HALF]=0
            if kind in ('U','KU','Ucut'):q[:,e]=dq[:,e]
            if kind in ('K','KU','Kall'):k[:,j,:HALF]=dk[:,j-1,:HALF]
            if kind=='Kall':z[0,j:,j]=(q[0,j:]@k[0,j])/SCALE+W['position.0'][j:e+1,j]
            z[0,e]=(k[0]@q[0,e])/SCALE+W['position.0'][e,:e+1]
            if kind in ('cut','Ucut'):z[0,e,j]=-t.inf
            if kind=='ctrl':z[0,e,j-1]=-t.inf
            if kind=='mass':
                z[0,e,j]=-t.inf; z[0,e,j]=t.logit(want)+t.logsumexp(z[0,e],0)
            return z
        try:
            m._scores=scores; cache={}; lp=m.forward(ids,cache)[0,e]
        finally:m._scores=orig
        assert not cache['copy'].any()
        near('attention vs stock edits',cache[name][0,e]-attn[ix])
        near('log vs stock edits',lp-out[ix].log_softmax(-1))
        near('prob vs stock edits',lp.exp()-out[ix].softmax(-1),1e-9); CHECKS[kind]+=1

def pack(rows):
    d=max(a.e+1 for a,_ in rows); ids=[];j=[];e=[]
    for site,pair in rows:
        u=m.encode(site.text); assert 1 not in u and site.x in XX and site.pq in PQ and 2<=site.k<=20 and site.j>=1
        assert all(ch in HAN for ch in u[site.j+1:-1]) and len(u)<=128
        u[site.j-1],u[-1]=m.encode(pair)
        for x in TN:
            u[site.j]=x;ids.append(u+[0]*(d-len(u)));j.append(site.j);e.append(site.e)
    ids=t.tensor(ids);j=t.tensor(j);e=t.tensor(e)
    assert ((ids[0::2]!=ids[1::2]).sum(1)==1).all() and (ids[t.arange(len(j)),j]==t.tensor(TN).repeat(len(rows))).all()
    return ids,j,e

def panel(label,sites,full,rich=True):
    rows=[(s,pq) for s in sites for pq in (PQ if full else [s.pq])]
    order=sorted(range(len(rows)),key=lambda i:rows[i][0].e)
    ne=len(EDITS) if rich else 2; out=t.empty((len(rows),ne,len(FIELDS)))
    for i in range(0,len(rows),32):
        idx=order[i:i+32]; out[idx]=reader(*pack([rows[k] for k in idx]),rich=rich)
    if rich:
        # Scores in EDITS order; each field vector in FIELDS order; ten decimals, no text.
        for (s,pq),data in zip(rows,out.tolist()):
            scores=[[round(v,10) for v in vec] for vec in data]
            row=[label,*s.key,s.k,s.pq if label!='grid' else '-',('T' if s.x=='~' else 'N') if label!='grid' else '-',pq,scores]
            RECORD.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
        CHECKS['paired rows']+=len(rows)
    return out.reshape(len(sites),len(PQ) if full else 1,ne,len(FIELDS))

def at(data,edit='live',field='G'):return data[...,EDITS.index(edit),FIELDS.index(field)]
def G(data,edit='live'):return at(data,edit)
def B(data,edit='live'):
    assert edit not in ('Kall','cut','ctrl','Ucut')
    return G(data,edit)-G(data,'Ucut' if edit in ('U','KU') else 'cut')
def cell(data,pq):return data[...,PQ.index(pq),:,:]

def anchor(pages):
    src=ribbons(pages,0,512)
    for k,g,c in ((3,-.42139,.26605),(16,.07232,.17317)):
        y=panel('anchor',construct(src,k),False,False)
        a,b=G(y).mean(),G(y,'cut').mean()
        gate(abs(a-g)<1e-5 and abs(b-c)<1e-5,'D123 controlled Q k',k,'G',fm(a),'cut',fm(b),'tolerance 0.00001')

def check_cases(sites):
    rows=[(s,pq) for s in sites for pq in PQ]; x=reader(*pack(rows),check=True)
    gate(float((G(x)-G(x,'cut')).abs().max())>.05,'nontrivial cut on stock-checked cases, max |G−cut|',fm((G(x)-G(x,'cut')).abs().max()))
    near('single-row vs batched',reader(*pack(rows[-1:]))-x[-1:])

# Reporting. Positive margins are tested on the paired per-source differences, not
# by comparing the endpoints of two marginal confidence intervals.
def endpoints(label,d):
    bt=Boot(len(d));log('ENDPOINT',label,'backgrounds',len(d),'all crossed; intervals resample sources within this panel')
    for pq in PQ:
        a=cell(d,pq)
        log(label,pq,'G',bt.text(G(a)),'positive',int((G(a)>0).sum()),'Gcut',bt.text(G(a,'cut')),'B',bt.text(B(a)),'ctrl',avg(G(a,'ctrl')))
        for mode in ('live','cut'):
            log(label,pq,mode,' '.join(k+'='+avg(at(a,mode,k)) for k in ('RN','RT','aT','aN','ptT','pnT','ptN','pnN')))
        log(label,pq,'intact−cut',' '.join(k+'='+avg(at(a,'live',k)-at(a,'cut',k)) for k in ('RN','RT','LtT','LnT','LtN','LnN')))
        log(label,pq,'G edits',' '.join(k+'='+avg(G(a,k)) for k in EDITS[3:]),'B edits',' '.join(k+'='+avg(B(a,k)) for k in ('K','U','KU','mass')))
        log(label,pq,'attention T/N',' '.join(k+'='+avg(at(a,k,'aT'))+'/'+avg(at(a,k,'aN')) for k in ('K','U','KU','mass')))


def errors(label,y,bt):
    # y is [source,length,PQ,edit,field]. Mean over length AFTER absolute value.
    diag={}
    for pq in PQ:
        a=cell(y,pq)
        for dest in dict.fromkeys([DD,'。'+pq[1]]):
            target=cell(y,dest); errs={}
            for mode in ('live','K','Kall','U','KU','mass'):
                diff=G(a,mode)-G(target); err=diff.abs().mean(1);errs[mode]=err
                b='NA' if mode=='Kall' else avg((B(a,mode)-B(target)).abs().mean(1))
                e=diff.mean(0).abs().mean()
                log('ERROR',label,pq,'to',dest,mode,'E',bt.text(err),'mean-curve',fm(e),'B_MAE',b,'RN_MAE',avg((at(a,mode,'RN')-at(target,'live','RN')).abs()),'RT_MAE',avg((at(a,mode,'RT')-at(target,'live','RT')).abs()))
            if pq!=dest:
                diag[pq,dest]=errs
                log('CLOSURE',label,pq,'to',dest,'E>=0.020',bool(errs['live'].mean()>=.02),'fraction error closed',' '.join(k+'='+fm(1-errs[k].mean()/errs['live'].mean()) for k in ('K','Kall','U','KU','mass')))
    return diag

def report_grid(y):
    bt=Boot(len(y)); ci=bt.text
    log('GRID k',*GRID,'| + = first tested positive mean, descriptive; no interpolation')
    for pq in PQ:
        a=cell(y,pq)
        for mode in EDITS:
            curve=G(a,mode).mean(0)
            first=next((k for k,x in zip(GRID,curve) if x>0),'none')
            log('curve',pq,mode,' '.join(fm(x) for x in curve),'first+',first)
        log('curve',pq,'B',' '.join(fm(x) for x in B(a).mean(0)),'crosses at endpoints',int(((G(a)[:,0]<0)&(G(a)[:,-1]>0)).sum()))
    endpoints('short3',y[:,0]); endpoints('long16',y[:,-1]);diag=errors('grid',y,bt)
    def rise(x):return x[:,-1]-x[:,0]
    A=True
    for pq in PQ:
        a=cell(y,pq);g=G(a);b=B(a); dg=rise(g);db=rise(b);ctrl=rise(G(a,'ctrl'));cut=rise(G(a,'cut'))
        log('RISE',pq,'G',ci(dg),'B',ci(db),'cut',ci(cut),'ctrl',ci(ctrl),'B−half',ci(db-.5*dg),'ctrl−cut',ci(ctrl-cut))
        log('RISE',pq,'edits',' '.join(k+'='+avg(rise(G(a,k))) for k in EDITS[3:]),'RN',ci(rise(at(a,'live','RN'))),'RT',ci(rise(at(a,'live','RT'))))
        if pq in (DD,'？。'):
            ok=bt.passpos(-g[:,0],g[:,-1],-b[:,0],db-.5*dg,ctrl-cut);A=A and ok
            log('A',pq,'all required margins positive',ok)
    log('Crossed rise effects: per background, absolute change in rise, averaged over the other mark')
    for alt in '？！':
        for title,measure in [('G',G),('B',B),('cut',lambda a:G(a,'cut'))]:
            slope={pq:rise(measure(cell(y,pq))) for pq in PQ}
            q=t.stack([(slope[p+alt]-slope[p+'。']).abs() for p in MARK],1).mean(1)
            p=t.stack([(slope[alt+v]-slope['。'+v]).abs() for v in MARK],1).mean(1)
            log('FACTOR',alt,title,'change Q',ci(q),'change P',ci(p),'Q−P',ci(q-p))
            if alt=='？' and title=='G':C=bt.passpos(q-p)
    h=diag['？。',DD];r=diag['？？',DD]
    hmargin=.5*h['live']-h['K'];win=h['live']-h['K'];umargin=.5*r['live']-r['U'];uwin=r['K']-r['U']
    log('B ？。 → 。。 E floor 0.020 intact',ci(h['live']),'K',ci(h['K']),'half−K',ci(hmargin),'sham−K',ci(win))
    log('D ？？ → 。。 E floor 0.020 intact',ci(r['live']),'U',ci(r['U']),'half−U',ci(umargin),'K−U',ci(uwin))
    predB=bt.passpos(hmargin,win) if h['live'].mean()>=.020 else None
    D=bt.passpos(umargin,uwin) if r['live'].mean()>=.020 else None
    return A,predB,C,D

def observed(z,sites,obs,matches):
    idx={a.key:i for i,a in enumerate(sites)};assert len(idx)==len(sites)
    def take(ss):return z[[idx[s.key] for s in ss],0]
    for b in BANDS:
        for pq in PQ:
            sub=obs[b,pq]; n=len(sub)
            if n:
                a=take(sub);bt=Boot(n)
                log('OBS',b,pq,'n',n,'G',bt.text(G(a)),'B',bt.text(B(a)),'cut',avg(G(a,'cut')),'K',avg(G(a,'K')),'Kall',avg(G(a,'Kall')),'U',avg(G(a,'U')),'KU',avg(G(a,'KU')),'RN RT live',avg(at(a,'live','RN')),avg(at(a,'live','RT')),'cut',avg(at(a,'cut','RN')),avg(at(a,'cut','RT')))
                for x,name in zip(XX,'TN'):
                    subx=[s for s in sub if s.x==x]
                    if subx:log('ORIGIN',b,pq,name,'n',len(subx),'G',avg(G(take(subx))))
            else:log('OBS',b,pq,'n 0 sparse; not estimated')
            if pq==DD:continue
            pairs=matches[b,pq];n=len(pairs)
            if not n:log('MATCH',b,pq,'n 0 sparse; not estimated');continue
            a=take([u for u,v in pairs]);c=take([v for u,v in pairs])
            log('MATCH',b,pq,'n',n,'descriptive only' if n<40 else 'descriptive','G',avg(G(a)),'vs 。。',avg(G(c)),'difference',avg(G(a)-G(c)),'B',avg(B(a)),'vs',avg(B(c)),'T',sum(u.x=='~' for u,v in pairs))

def main():
    t.set_grad_enabled(False);t.set_default_dtype(t.float64)
    log('D190 | 2026-12-27 | Does a question start the same stanza clock? | daughter-eim1 | D123 controlled Q anchor | D53 archive')
    log('PQ = earlier and current mark. X=T (~) or N (newline ⏎). k intervening Han. Scores are raw vocabulary only, no copying, masking or temperature. D53 original generation at 0.85; bare ~ + 80.')
    log('RN and RT: for each output change in log P(output)/P(Han) from X=T to N. G=RN−RT in nats. B=G−Gcut. LtN = log P(T)/P(Han) with X=N. ptN=P(T) with X=N. aX=attention weight. ctrl=remove X−1, cut=remove X.')
    log('K: stop predecessor half for single L0H0 read. Kall: every causal read. U: stop query over all slots in final L0H0. KU=both final only. Ucut: U then cut. mass: only final weight to X from 。。. In B edits use Ucut for U/KU.')
    log('Pointwise 95% paired whole-source bootstrap, 2000 draws. <40 sparse. E: mean absolute error in G across paired sources and grid, NOT error in means. 0.020 floor. No natural votes.')
    pins=audit('START'); make_tables(); stage('Archive checks');pages=archive()
    stage('D123 anchor and unpadded intervention checks');anchor(pages)
    src=ribbons(pages,2048,384);check_cases([construct(src,3)[0],construct(src,16)[32]])
    stage('Natural eligibility, D53 index >=4096');fact,obs,matches,sites=natural(pages);del pages
    check_cases([fact[b][0] for b in BANDS]);score_table()
    log('scores.jsonl.gz layout [panel,seed,j,e,k,originPQ,originX,PQ,vectors]; zero-based X=j,Q=e. Edits',EDITS,'fields',FIELDS)
    blocks=[]
    for k in GRID:
        stage('controlled grid k',k); blocks.append(panel('grid',construct(src,k),True))
    y=t.stack(blocks,1); del blocks
    stage('Controlled readout 384 source pairs; gap k=3 and k=16');votes=report_grid(y)
    for b in BANDS:
        stage('Natural same-page crossed backgrounds',b,'2–4' if b=='short' else '12–20')
        d=panel('nat'+b,fact[b],True);endpoints('nat'+b,d);errors('nat'+b,d[:,None],Boot(len(d)))
    stage('Natural original P,Q with X swap + exact matches on k,end,origin X; alternate views not independent')
    d=panel('obs',sites,False);observed(d,sites,obs,matches)
    stage('Checks and decision')
    for key,v in sorted(ERR.items()):log('max error',key,'%.4e'%v)
    log('check counts',dict(CHECKS));gate(len(set(CHECKS[k] for k in EDITS))==1 and CHECKS['live']>0 and max(ERR.values())<1e-8,'stock, surgery, reference and sham checks')
    poem=m.generate('~',80,temperature=.85,seed=20261227);Path('poem.txt').write_text(poem,encoding='utf8');log('stock ritual only seed 20261227',poem.replace('\n','⏎'))
    gate(pins==audit('END'),'all hashes unchanged')
    wins=sum(v is True for v in votes);verdict='SUPPORTED' if wins==4 else ('PARTIALLY SUPPORTED' if wins else 'REFUTED')
    log('D190',' '.join(k+'='+str(v) for k,v in zip('ABCD',votes)),'(None unresolved)',verdict,f'{wins}/4')
    stage('D190 COMPLETE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as OUT,gzip.open('scores.jsonl.gz','wt',encoding='utf8',compresslevel=2) as RECORD:
        main()
