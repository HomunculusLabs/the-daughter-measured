"""D131. Run in this directory: dispatcher/dpy analyze.py
Stock only; the intervention replaces one incoming value on one edge, not a word in the embedding table.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, random, gzip, re, hashlib, json, os, time, math, traceback
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from itertools import product
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd()
sys.path.insert(0,str(HERE.parents[1]))
import torch as t
from tools.common import WDIR,load
from torch.nn.functional import pad,linear

t.set_default_dtype(t.float64)
t.set_num_interop_threads(1)
WT=Path(WDIR)/'model.safetensors'
PINS={'weights':(WT,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),
      'protocol':(Path('PREREG.md'),'bf3e4932bffed7462692cecaf033b4bd2efdc0306bc76ac38bc4033d7e45f189'),
      'D83':(HERE.parent/'20261225-burn-D83/stock.jsonl','647239e362b3c5efc3c2c7b89f404da385e0d2bd01de1c7fb4f122886e17f71d'),
      'D53':(HERE.parent/'20261225-wave7-D53/poems.jsonl.gz','fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'),
      'D26-repl':(HERE.parent/'20261225-burn-D26-repl/fresh.jsonl.gz','f927984137853491f48e1be635127b754b1e2a666cc8d58102ee2a9fe1b8ba12')}
T0=time.monotonic()
X='我你妳吾汝君'; TARGET='愛疼給'; OTHER='月來唱'; CUES=TARGET+OTHER
# orientation: F minus S while reading, second minus first when writing
PAIRS=[(0,1),(0,2),(3,4),(3,5),(0,4),(0,5),(3,1),(3,2),(1,2),(4,5),(0,3)]
REP=['你妳','汝君','我吾']; F,S=map(t.tensor,zip(*PAIRS))
SUB=t.stack((F,S),1).flatten()   # two complete recipient contexts per contrast
HELD=[(k,3-a,d) for k,(a,b) in enumerate(PAIRS[:8]) for d in [1,2,4,5] if d!=b]
STR=[i for i,(k,c,d) in enumerate(HELD) if k<4 and (c<3)==(d<3)]
assert len(HELD)==24 and len(STR)==8
HK,HC,HD=map(t.tensor,zip(*HELD)); labels=['role','rest','sound','own']
# Coefficients for a four-input permutation-average marginal contribution
SH=t.zeros(16,4)
for k,j in product(range(16),range(4)):
    if not k&(1<<j):
        v=1/(4*math.comb(3,k.bit_count())); SH[k,j]-=v; SH[k+(1<<j),j]+=v
ERR=defaultdict(float)

def log(*a): print(*a,flush=True)
def clock(): return f'{time.monotonic()-T0:.1f}s'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pins(stage):
    for name,(p,h) in PINS.items():
        a=digest(p)
        if name=='protocol':
            log('GATE',stage,'prereg with notes sha256',a)
            a=hashlib.sha256(p.read_bytes().split(b'\n## Run notes')[0]).hexdigest()
        log('GATE',stage,name,'sha256',a); assert a==h
    log('code sha256',digest('analyze.py'))
def check(name,d,eps=1e-8):
    v=float(t.as_tensor(d).abs().max()); ERR[name]=max(ERR[name],v)
    assert v<eps,(name,v)
def rms(x): return x*(x.square().mean(-1,keepdim=True)+1.e-6).rsqrt()
def fmt(x): return f'{float(x):+.5f}'
def line(vec):return ' '.join(fmt(d) for d in vec)
def avg(x):return x.mean(-1)
def key(b,c): return ('也' if b else '')+c

def read(m,name,n,start):
    path=PINS[name][0]
    openf=gzip.open if path.suffix=='.gz' else open
    allowed=set(m.vocab)-{'＊'}
    with openf(path,'rt',encoding='utf8') as fp:
        for i,s in enumerate(fp):
            p=json.loads(s);assert len(p)==81 and p.startswith('~') and allowed.issuperset(p)
            if i in (0,n//2,n-1): assert p==m.generate('~',80,temperature=.85,seed=start+i)
            yield start+i,p
    assert i+1==n
    log('GATE',name,'stock bare ~',n,'seeds',start,'to',start+n-1,'80 draws 0.85 charset & generate 3/3 PASS')

class Model:
    def __init__(self,m):
        self.m=m; self.w=w=m.W; self.D=D=w['descriptors']; self.ix=m.encode(X)
        assert self.ix==[m.id[c] for c in X] and 1 not in m.encode(X+CUES+'也')
        assert t.equal(w['bias'][0:1].expand_as(w['bias']),w['bias'])
        cnt=(w['bias'][0]-w['bias'][0].min()).exp().round().long()-1
        assert cnt.sum()==57330
        def parts(side):
            q=w[side+'.meaning']; d=D[:,self.ix]
            other=[j for j in range(96) if j not in (2,3)]
            return t.stack([(q[:,ix]@d[ix]).T for ix in ([2,3],other,list(range(96,128)))]+[w[side+'.word'].T[self.ix]],1)
        self.inp=parts('input'); self.out=parts('output')
        check('input parts',self.inp.sum(1)-m.embed[self.ix]);check('output parts',self.out.sum(1)-m.unembed[self.ix])
        self.u=m.unembed[self.ix];self.bias=w['bias'][0,self.ix]
        self.ov=w['layers.0.heads.0.v'].T@w['layers.0.heads.0.o'].T
        self.norm=rms(m.embed); H=self.norm[self.ix]
        bits=((t.arange(16)[:,None]>>t.arange(4))%2).bool()[None,:,:,None]
        mix=t.where(bits,self.inp[F,None],self.inp[S,None]).sum(2)
        gain=(m.embed[self.ix].square().mean(-1,keepdim=True)+1e-6).rsqrt()
        # 17th variant: role-only difference with a common gain, not re-normalized
        fix=H[S]+(gain[F]+gain[S])/2*(self.inp[F,0]-self.inp[S,0])
        self.hybrid=t.cat((rms(mix),fix[:,None]),1)
        check('donor S',self.hybrid[:,0]-H[S]);check('donor F',self.hybrid[:,15]-H[F])
        self.dv=((self.hybrid.repeat_interleave(2,0)-H[SUB,None])@self.ov)
        self.reg={}
        for j,ch in enumerate(m.vocab):
            self.reg[ch]=int(D[85,j]>.3)-int(D[84,j]>.3)
        for j,ch in enumerate(X):
            v=self.ix[j];tags=t.where(D[:96,v]>.3)[0].tolist()
            assert self.reg[ch]==(-1 if j<3 else 1) and (2 in tags)==(j in (0,3)) and (3 in tags)==(j not in (0,3))
            log('word',ch,'count',int(cnt[v]),'rows',tags)
        # Nonpronoun panel design is frozen before reading a history.
        pool=[c for j,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff' and c not in X+CUES+'也'
              and self.reg[c] and not (D[[2,3,4,5,73,74],j]>.3).any()]
        self.pool=''.join(pool); self.poolix=m.encode(self.pool)
        def count(c):return int(cnt[m.id[c]])
        log('controls exclusive-register pools',[(ch,count(ch)) for ch in pool]);rng=random.Random(13139)
        panels=[]
        for i in range(39):
            q=''
            for ch in X:
                ok=[c for c in pool if self.reg[c]==self.reg[ch] and c not in q]
                ok.sort(key=lambda c:abs(math.log1p(count(c))-math.log1p(count(ch))))
                q+=rng.choice(ok[:4])
            panels.append(q);log('control-panel',i,q,'counts',*[count(c) for c in q])
        self.pan=t.tensor([[pool.index(c) for c in q] for q in panels]);self.uid=m.unembed[self.poolix]
        self.cdv=(self.norm[self.poolix][None]-H[:,None])@self.ov
        log('panel count',len(panels),'unique',len(set(panels)),'order',X)
    def mlp(self,x,i):
        l=f'layers.{i}';return x+linear(linear(rms(x),self.w[l+'.first']).relu(),self.w[l+'.second'])
    def slow(self,ids,pos,subject,alt):
        # Full literal computation including shifted half-keys, but split out exactly one attention edge.
        m=self.m;w=self.w;x=m.embed[ids];ix=t.arange(len(ids))
        for i in (0,1):
            h=rms(x);adder=0
            for j in (0,1):
                n=f'layers.{i}.heads.{j}';a=m._scores(h,n,j).softmax(-1);v=linear(h,w[n+'.v']);g=a@v
                if i==j==0:
                    v[ix,subject]=linear(alt,w[n+'.v']);g[ix,pos]=(a[ix,pos,None,:]@v)[:,0]
                adder=adder+linear(g,w[n+'.o'])
            x=self.mlp(x+adder,i)
        return rms(x[ix,pos])

class Page:
    """Cache each intact receiver up to the last cue. Only this cue is ever recomputed."""
    def __init__(self,model,hist,chars,suffix):
        m=model.m;w=model.w;self.model=model
        b=len(hist);r=len(chars);N=b*r;I=t.arange(N);self.b=b;self.r=r
        s=t.tensor([len(x) for x in hist]).repeat_interleave(r);p=s+len(suffix);T=int(p.max())+1
        ids=t.zeros(N,T,dtype=t.long)
        for k,u in enumerate(hist):ids[k*r:(k+1)*r,:len(u)]=t.tensor(m.encode(u))
        ids[I,s]=t.tensor(m.encode(chars)).repeat(b)
        for j,c in enumerate(suffix): ids[I,s+j+1]=m.id[c]
        assert not (ids==1).any() and T<=128
        self.ids,self.p,self.s=ids,p,s
        h=model.norm[ids];x=m.embed[ids];add=0
        for j in (0,1):
            n=f'layers.0.heads.{j}';a=m._scores(h,n,j).softmax(-1)
            if j==0:self.a=a[I,p,s]
            add=add+linear(a@linear(h,w[n+'.v']),w[n+'.o'])
        x=x+add;self.z=x[I,p];q=rms(model.mlp(x,0));self.banks=[]
        for j in (0,1):
            n=f'layers.1.heads.{j}';k=linear(q,w[n+'.k']);v=linear(q,w[n+'.v'])
            # A self key keeps its previous half even under edits. Put self in a separate column.
            prev=k[I,p-1,:64].clone();k=t.cat((pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)
            bias=w['position.'+str(j)][p,:T].masked_fill(t.arange(T)[None]>=p[:,None],-t.inf)
            self.banks.append((n,k,v,prev,bias,w['position.'+str(j)][p,p]))
        self.raw=self.finish(t.arange(r),t.zeros(r,1,128))[:,:,0]
    def finish(self,who,dv):
        # dv in output/residual coordinates: (V' - V) O. Broadcast over histories.
        model=self.model;w=model.w;B=self.b;R=len(who);K=dv.shape[1]
        ix=(t.arange(B)[:,None]*self.r+who[None,:]).flatten()
        x=self.z[ix,None]+self.a[ix,None,None]*dv.repeat(B,1,1)
        x=model.mlp(x,0);h=rms(x);total=0
        for n,k,v,prev,bias,diag in self.banks:
            query=linear(h,w[n+'.q'])/math.sqrt(128)
            past=query@k[ix].transpose(1,2)+bias[ix,None,:]
            own=(query[...,:64]*prev[ix,None]).sum(-1)+(query[...,64:]*linear(h,w[n+'.k'][64:])).sum(-1)+diag[ix,None]
            a=t.cat((past,own[...,None]),-1).softmax(-1)
            att=a[...,:-1]@v[ix]+a[...,-1:]*linear(h,w[n+'.v'])
            total=total+linear(att,w[n+'.o'])
        return rms(model.mlp(x+total,1)).view(B,R,K,128)
    def stock(self):
        m=self.model.m;cache={};N=len(self.ids);I=t.arange(N)
        logp=m.forward(self.ids,cache)[I,self.p]
        cp=cache['copy'][I,self.p];base=logp.exp().scatter_add(1,self.ids,-cp)
        base=base/base.sum(-1,keepdim=True);assert float(base.min())>0
        logits=linear(self.raw,m.unembed,m.W['bias'][0]);v=logits.softmax(-1)
        check('vocab prob vs stock minus copy',v.flatten(0,1)-base)
        check('subject attention vs stock',cache['layers.0.heads.0'][I,self.p,self.s]-self.a)
        return logits,v,logp.view(self.b,self.r,-1)
    def game(self,probe):
        md=self.model
        g=self.finish(SUB,md.dv).view(self.b,len(PAIRS),2,17,128)
        check('identity F',g[:,:,0,15]-self.raw[:,F]);check('identity S',g[:,:,1,0]-self.raw[:,S])
        if probe:
            # Both recipient directions; include full, hybrid and fixed-gain donors.
            n=min(3,self.b);ix=(t.arange(n)[:,None]*6+SUB).flatten()
            for k in (0,1,6,11,15,16):
                alt=md.hybrid[:,k].repeat_interleave(2,0).repeat(n,1)
                ref=md.slow(self.ids[ix],self.p[ix],self.s[ix],alt)
                check('edge slow vs fast',ref-g[:n,:,:,k].reshape(-1,128))
        return g


def anchor(md):
    pages=[];nat=Counter();pat=re.compile('[我你]愛')
    for _,p in read(md.m,'D83',2048,83000001):
        hit=pat.search(p[:-1])
        if hit:
            pages.append(p[:hit.start()]);nat[p[hit.start()]]+=1
    log('D83 anchor first eligible',len(pages),nat);assert len(pages)==631
    for b,pg,mg in [(0,.680251,5.270415),(1,.473549,3.685051)]:
        vals=[]
        for k in range(0,len(pages),32):
            p=Page(md,pages[k:k+32],'我你',key(b,'愛'));z,v,_=p.stock()
            u,w=md.ix[1],md.ix[0];vals.append(t.stack((v[:,0,u]-v[:,1,u],(z[:,0,u]-z[:,0,w])-(z[:,1,u]-z[:,1,w])),1))
        gap,margin=t.cat(vals).mean(0);log('D83 anchor',key(b,'愛'),'P(你) gap %.6f margin %.6f'%(gap,margin),clock());assert abs(gap-pg)<1e-6 and abs(margin-mg)<1e-6
    log('ANCHOR PASS D83')

def samples(md):
    # Store the original X but never use the continuation as a filter or input.
    native=defaultdict(list);pat=re.compile('(['+X+'])(也?)(['+CUES+'])')
    for seed,p in read(md.m,'D53',290000,53000001):
        hit=pat.search(p[:-1])
        if hit:
            x,g,c=hit.groups();native[(int(bool(g)),c)].append((seed,p[:hit.start()],x))
    rnd=random.Random(13127);out={}
    for b,c in product(range(2),CUES):
        v=native[b,c];a=rnd.sample(v,min(len(v),160));out['native',b,c]=a
        def tab(q):
            cnt=Counter(x for _,_,x in q);return ' '.join(f'{ch}:{cnt[ch]}' for ch in X)
        log('NATIVE census',key(b,c),len(v),tab(v),'sample',len(a),tab(a))
    del native
    sets={k:[] for k in ('planted','old','modern','clean')}
    for i,(seed,p) in enumerate(read(md.m,'D26-repl',20000,1726030001)):
        if i<256: sets['planted'].append((seed,p[:1+(37*i+13)%78],'-'));continue
        score=sum(md.reg[c] for c in p[:17] if c not in X)
        for nm,take,l in (('old',score>0,17),('modern',score<0,17),('clean',not set(X).intersection(p[:13]),13)):
            if take and len(sets[nm])<64: sets[nm].append((seed,p[:l],'-'))
    for nm,rows in sets.items():
        log('HISTORIES',nm,len(rows),'length range',min(len(h) for _,h,_ in rows),max(len(h) for _,h,_ in rows)); assert len(rows)==(256 if nm=='planted' else 64)
        for b,c in product(range(2),CUES if nm=='planted' else TARGET):out[nm,b,c]=rows
    return out

# Metrics operate on paired logit differences [batch, subject pair, output id].
def cells(d): return d[:,HK,HD]-d[:,HK,HC]
def exact(d):return d[:,t.arange(4),S[:4]]-d[:,t.arange(4),F[:4]]
def repeats(d):return .5*(d[:,t.arange(8,11),S[8:]]-d[:,t.arange(8,11),F[8:]])
def ht(d):return avg(cells(d)[:,STR])
def validate_metrics():
    role=t.tensor([1.,-1.,-1.,1.,-1.,-1.]);diag=-t.eye(6)
    for nm,z,expected in [('flat',t.zeros(6,6),(0,0,0)),('diagonal cost 1',diag,(0,2,1)),('role only',-role[:,None]*role[None]/4,(1,1,0))]:
        d=(z[F]-z[S])[None];h,e,r=expected
        for v,q in zip((cells(d),exact(d),repeats(d)),expected):check('synthetic metric',v-q)
        log('artificial metric unit check',nm,'H E R',line([ht(d)[0],avg(exact(d))[0],avg(repeats(d))[0]]))
    log('REGISTERED H cells (subjects → objects s/f):',' '.join(X[PAIRS[k][0]]+X[PAIRS[k][1]]+'→'+X[d]+'/'+X[c] for k,c,d in [HELD[j] for j in STR]))

def control(md,h,suffix,p,results):
    # All four benchmarks: one set of pseudo-words is used for both sides in NN, with disjoint slots.
    n=len(h);pan=md.pan;B=len(pan)
    other=Page(md,h,md.pool,suffix).raw
    real=p.raw[:n];real_d=real[:,F]-real[:,S]
    pseudo_d=other[:,pan[:,F]]-other[:,pan[:,S]] # n x panel x contrast x width
    vs_pron=linear(pseudo_d,md.u)
    vs_pseudo=t.einsum('ndh,bih->nbdi',real_d,md.uid[pan]);nn=t.einsum('nbdh,bih->nbdi',pseudo_d,md.uid[pan])
    # On actual pronominal recipients, swap only the sender values. Control keys do not enter here.
    fake=linear(p.finish(t.arange(6),md.cdv)[:n],md.u)
    def donor(sub):return (fake[:,F,pan[:,sub]]+fake[:,S,pan[:,sub]])*.5
    v_d=donor(F)-donor(S)
    tab={nm:ht(dd.flatten(0,1)).view(n,B) for nm,dd in zip(('NP','PN','NN','NPvalue'),(vs_pron,vs_pseudo,nn,v_d))}
    tab['real']=results['H'][:n];tab['realV']=results['V'][:n]
    return tab

def analyze_batch(md,rows,suffix,probe,shams):
    b=len(rows);h=[u for _,u,_ in rows];p=Page(md,h,X,suffix)
    logits,v,lp=p.stock();z=logits[:,:,md.ix];mix=lp[:,:,md.ix]
    g=p.game(probe)
    whole=z[:,F]-z[:,S];mp=mix[:,F]-mix[:,S];d=p.raw[:,F]-p.raw[:,S]
    check('full logit vs bias-free',whole-linear(d,md.u))
    # (batch, contrast, recipient, donor mask, 6) -> average over recipient background
    game=linear(g,md.u);ga=game.mean(2);vv=ga[:,:,15]-ga[:,:,0]
    two=game[:,:,:,15]-game[:,:,:,0]
    check('V symmetric',vv-two.mean(2));check('V plus rest',vv+((game[:,:,0,15]-game[:,:,1,15])+(game[:,:,0,0]-game[:,:,1,0]))*.5-whole)
    # Evaluate the four-player game for ALL held pairs, including cross-register subject contrasts.
    gg=cells(ga.permute(0,2,1,3).flatten(0,1)).view(b,17,-1).transpose(1,2)
    phi=gg[:,:,:16]@SH;checks=gg[:,:,15]-gg[:,:,0]
    check('Shapley full 24',phi.sum(-1)-checks);check('all V held',checks-cells(vv))
    led=[]
    for arr,ref in ((d,whole),(g[:,:,:,15].mean(2)-g[:,:,:,0].mean(2),vv)):
        ledger=t.stack([cells(linear(arr,md.out[:,j])) for j in range(4)],-1)
        check('readout accounting',ledger.sum(-1)-cells(ref));led.append(ledger)
    def directions(a):return avg(a[:,STR[:4]]),avg(a[:,STR[4:]])
    # Report the probability mass of both held candidates together, averaged over both subjects and all cells.
    def pairmass(probs):
        a=probs[:,F[HK],HD]+probs[:,F[HK],HC];b0=probs[:,S[HK],HD]+probs[:,S[HK],HC]
        return (a+b0)*.5
    mass=pairmass(v[:,:,md.ix]);valH=cells(whole);valV=cells(vv)
    metrics={};m=metrics
    for nm,j in [('H',valH),('V',valV),('mix',cells(mp)),('mass',mass)]:
        m[nm]=avg(j[:,STR]);m[nm+'_MC'],m[nm+'_CM']=directions(j);m[nm+'_CM-MC']=m[nm+'_CM']-m[nm+'_MC']
    m['E']=avg(exact(whole));m['EV']=avg(exact(vv));m['E-H']=m['E']-m['H'];m['EV-V']=m['EV']-m['V']
    m['E_mix']=avg(exact(mp));m['all24']=avg(valH);m['all24V']=avg(valV)
    m['V-.5H']=m['V']-.5*m['H'];m['restRoutes']=m['H']-m['V']
    m['attention']=p.a.view(b,6).mean(1)
    for nm,dd in [('R',whole),('RV',vv),('Rmix',mp)]:
        for j,s in enumerate(REP):m[nm+s]=repeats(dd)[:,j]
    for j,nm in enumerate(labels):
        m[nm]=avg(phi[:,STR,j]);m[nm+'_MC'],m[nm+'_CM']=directions(phi[:,:,j]);m['out_'+nm]=avg(led[0][:,STR,j]);m['vout_'+nm]=avg(led[1][:,STR,j])
    for nm,i,j in [('roleAlone',1,0),('roleLast',15,14),('noRole',14,0),('fixedGain',16,0)]:m[nm]=avg((gg[:,:,i]-gg[:,:,j])[:,STR])
    m['role-.5V']=m['role']-.5*m['V']
    m['recipientF']=ht(two[:,:,0]);m['recipientS']=ht(two[:,:,1]);check('receiver reconciliation',m['V']-(m['recipientF']+m['recipientS'])/2)
    actual=None
    if rows[0][2]!='-':
        actual=[]
        for i,(_,_,ch) in enumerate(rows):
            u=X.index(ch);j=0 if u in (0,3) else 1
            wh=[k for k in STR if PAIRS[HELD[k][0]][j]==u];assert len(wh) in (2,4)
            # Only one endpoint, on recipient's spelling. Neither candidate is that spelling.
            score=avg(cells(two[i:i+1,:,j])[:,wh])[0];actual.append(score)
        m['actual']=t.stack(actual)
    tab=None
    if shams:tab=control(md,h[:shams],suffix,p,metrics)
    details=t.cat([q[...,None] for q in (valH,valV,cells(mp),mass)]+[phi],2)
    exactmat=t.stack([exact(whole),exact(vv)],2)
    assert all(t.isfinite(x).all() and len(x)==b for x in list(metrics.values())+[details,exactmat])
    return metrics,details,exactmat,tab


def concat(ds):
    return {k:t.cat([d[k] for d in ds]) for k in ds[0]}
def stackmean(q):return t.stack(q).mean(0)
def report_detail(stream,source,b,cue,detail,exacttab):
    for i,(k,c,d) in enumerate(HELD):
        a,z=PAIRS[k];stream.writerow([source,b,cue,X[a]+X[z],X[d]+'/'+X[c],int(i in STR),*('%.9f'%x for x in detail[i])])
    if cue==TARGET:
        log('MATRIX',source,b,cue,'F/S → s/f | H V pointer-on pair-mass role rest sound own, primary marked *')
        for i,(k,c,d) in enumerate(HELD):
            a,z=PAIRS[k];log('*' if i in STR else '-',X[a]+X[z]+'→'+X[d]+'/'+X[c],line(detail[i]))
    if source in ['native','planted']:
        log('EXACT',source,b,cue,'E EV',*[X[a]+X[z]+':'+line(exacttab[i]) for i,(a,z) in enumerate(PAIRS[:4])])

def bootstrap(ds,native,salt):
    # All metrics share indices. Within a planted set every cue uses the same pages, in the same order.
    keys=list(ds[0]);arrays=[t.stack([q[k] for k in keys],1) for q in ds]
    if not native:arrays=[stackmean(arrays)]
    rng=t.Generator().manual_seed(131000+salt);boot=[]
    for a in arrays:
        n=len(a);idx=t.randint(n,(2000,n),generator=rng)
        w=t.zeros(2000,n).scatter_add_(1,idx,t.ones(2000,n));boot.append(w@a/n)
    mean=stackmean([a.mean(0) for a in arrays]);lo,hi=t.quantile(stackmean(boot),t.tensor([.025,.975]),dim=0)
    return {key:tuple(map(float,q)) for key,q in zip(keys,zip(mean,lo,hi))}
def fmtCI(q):return '%+.5f [%+.5f, %+.5f]'%q
def controls(source,b,cc,ctl,save):
    rows=[ctl[source,b,c] for c in cc];passed=True
    for k in ['NP','PN','NN','NPvalue']:
        m='realV' if k=='NPvalue' else 'real'
        null=stackmean([d[k].mean(0) for d in rows]);real=stackmean([d[m].mean(0) for d in rows]);assert t.isfinite(null).all()
        beaten=int((null.abs()<real.abs()).sum());passed &= beaten>=37
        log('SHAM',source,b,cc,k,'frames',','.join(str(len(d[k])) for d in rows),'real',fmt(real),'abs median p95 max',line(t.quantile(null.abs(),t.tensor([.5,.95,1.]))),f'beaten {beaten}/39')
        for j,val in enumerate(null): save.writerow([source,b,cc,k,j,'%.10f'%real,'%.10f'%val])
    return passed

def panel(md,smp):
    store={};details={};ctl={};exacts={};votes={};tally=0
    # File handles are local run artifacts, never source notes.
    with open('frames.tsv','w',encoding='utf8',newline='') as fp,open('cells.tsv','w',encoding='utf8',newline='') as fc,open('benchmarks.tsv','w',encoding='utf8',newline='') as fs:
        writer,cell,sham=(csv.writer(f,delimiter='\t',lineterminator='\n') for f in (fp,fc,fs))
        cell.writerow(['source','bridge','cue','F/S','s/f','strict','H','V','mixture','mass','role','rest','sound','own'])
        sham.writerow(['source','bridge','cue','family','panel','real','control'])
        names=None
        for tag,rows in smp.items():
            source,b,c=tag;main=source in ('native','planted');n=len(rows);suffix=key(b,c)
            if not n:
                log('STRATUM',source,suffix,'n=0 absent');continue
            blocks=[];tests=[];extra=[];ex=[]
            for i in range(0,n,16):
                r=rows[i:i+16];probe=source=='planted' and i==0 and c in '愛月'
                count=min(len(r),max(0,48-i)) if main else 0
                met,dd,e,table=analyze_batch(md,r,suffix,probe,count)
                blocks.append(met);extra.append(dd);ex.append(e)
                if count:tests.append(table)
            if tests:ctl[tag]=concat(tests)
            stats=concat(blocks);store[tag]=stats;tally+=n
            if names is None:
                names=[a for a in stats if a!='actual']+['actual'];writer.writerow(['source','bridge','cue','seed','subject_index','original','history_json']+names)
            assert set(stats)==(set(names) if source=='native' else set(names[:-1]))
            for j,(seed,h,ch) in enumerate(rows):writer.writerow([source,b,c,seed,len(h),ch,json.dumps(h,ensure_ascii=False)]+[('%.10g'%stats[k][j] if k in stats else '') for k in names])
            details[tag]=t.cat(extra).mean(0);exacts[tag]=t.cat(ex).mean(0)
            report_detail(cell,*tag,details[tag],exacts[tag])
            log('STRATUM',source,suffix,'n='+str(n),'low-n' if n<32 else 'ok',clock())
            ci=bootstrap([stats],True,tally)
            log('mean',*(k+'='+fmt(q[0]) for k,q in ci.items()))
            log('by-frame CI',*(k+': '+fmtCI(ci[k]) for k in ('H','V','role','RV你妳','RV汝君')+(('actual',) if source=='native' else ())))
            if source=='native':
                log('actual-recipient',suffix,'original:n V',*[x+':'+str(len(vals))+' '+fmt(sum(vals)/len(vals)) for x in X if (vals:=[float(stats['actual'][i]) for i,r in enumerate(rows) if r[2]==x])])
            if main: controls(source,b,c,ctl,sham)
            fp.flush();fc.flush();fs.flush()
        log('TOTAL frame × suffix rows',tally,'× 6 subject forms. NP = control subjects; PN = control objects; NN = both; NPvalue = matched edge on real recipients.')
        log('Registered analysis: 95% paired background intervals, 2000 draws. H: other-register held out; V: L0H0 subject value toward last cue only; MC modern to classical; CM reverse. H and V in nats; mass unscaled.')
        log('Rules: A lower >0.25 H,V both directions positive all targets positive V >= half H; B >=37/39 each; C person >= half positive leads own and sound, fixedGain positive; D cost lower >0.1 both; thin n<32.')
        data={}
        for sn,source in enumerate(('native','planted','old','modern','clean')):
            for b in (0,1):
                main=sn<2
                for j,cc in enumerate((TARGET,OTHER) if main else (TARGET,)):
                    used=''.join(c for c in cc if (source,b,c) in store)
                    if not used:
                        log('NO PANEL',source,b,cc);continue
                    tags=[(source,b,c) for c in used];allrows=[store[k] for k in tags]
                    counts=[len(q['H']) for q in allrows];thin=used!=cc or min(counts)<32
                    D=stackmean([details[k] for k in tags]);E=stackmean([exacts[k] for k in tags])
                    ci=bootstrap(allrows,source=='native',10000+100*sn+10*b+j);data[source,b,cc]=ci
                    log('\nPANEL',source,'bridge',b,used,'N',counts,'thin',thin)
                    for k,q in ci.items():log(f'{k:15s}',fmtCI(q))
                    report_detail(cell,source,b,used,D,E)
                    check('pooled ledger V',sum(ci[k][0] for k in labels)-ci['V'][0]);check('pooled V',D[STR,1].mean()-ci['V'][0]);check('pooled H',D[STR,0].mean()-ci['H'][0]);check('pooled E',E[:,0].mean()-ci['E'][0])
                    if not main:continue
                    B=controls(source,b,used,ctl,sham)
                    if j:continue
                    mu=lambda k:ci[k][0];lo=lambda k:ci[k][1];hi=lambda k:ci[k][2]
                    A=all(lo(k)>.25 and min(mu(k+'_MC'),mu(k+'_CM'))>0 and all(row[k].mean()>0 for row in allrows) for k in ['H','V']) and mu('V')>=.5*mu('H')
                    C=mu('role')>max(abs(mu('sound')),abs(mu('own'))) and mu('role')>=.5*mu('V') and mu('fixedGain')>0
                    R='penalty' if all(lo('RV'+z)>.1 for z in REP[:2]) else 'exclude' if all(hi('RV'+z)<.1 for z in REP[:2]) else 'mixed'
                    weak=max(hi('H'),hi('V'))<=.25 and lo('E')>.5 and R=='penalty'
                    votes[source,b]=(A,B,C,R,thin,weak)
                    log('VOTES',source,b,'thin',thin,'A',A,'B',B,'C',C,'D',R,'repeat_branch',weak,'H_CM>MC',lo('H_CM-MC')>0,'V_CM>MC',lo('V_CM-MC')>0)
                    log('TARGET summary',source,b,'positive held cells',int((D[:,0]>0).sum()),'/24 full',int((D[:,1]>0).sum()),'/24 V','strict',int((D[STR,0]>0).sum()),'/8 full',int((D[STR,1]>0).sum()),'/8 V','min full',fmt(D[:,0].min()),'min V',fmt(D[:,1].min()))
                    if min(abs(mu('H')),abs(mu('V')))>1e-7:
                        log('TARGET ratios',source,b,'V/H %.5f role/V %.5f H/E %.5f'%(mu('V')/mu('H'),mu('role')/mu('V'),mu('H')/mu('E') if mu('E') else math.nan))
                if main and (source,b,TARGET) in data and (source,b,OTHER) in data:
                    log('cue selectivity target minus available control means (inspect thin)',source,b,*[k+':'+fmt(data[source,b,TARGET][k][0]-data[source,b,OTHER][k][0]) for k in ('H','V','mass')])
        def verdict(b):
            if not all((name,b) in votes for name in ('native','planted')):return 'UNRESOLVED'
            v=[votes[name,b] for name in ('native','planted')]
            if any(z[4] for z in v):return 'UNRESOLVED'
            if all(z[0] and z[1] for z in v):return 'SUPPORTED'
            if all(z[5] for z in v):return 'FAVOR REPEAT'
            if any(z[0] for z in v):return 'PARTIAL'
            return 'NO CLEAR CASE'
        log('REGISTERED direct',verdict(0),'across 也',verdict(1))
        log('VOTES summary',votes)

@t.inference_mode()
def run():
    log('D131 daughter-eim1 | 20261227-burn-D131 | D83 follow-up | person or exact repeat?')
    pins('start')
    try: m=load(threads=1)
    except Exception as err:
        log('blocked: model load',err);raise
    log('stock',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),m.embed.dtype,m.embed.device,'K half shift 64 width 128')
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and os.nice(0)>=15
    validate_metrics();md=Model(m);anchor(md)
    smp=samples(md);panel(md,smp)
    for k,v in ERR.items():log('GATE',k,'max abs %.4g'%v)
    assert 'edge slow vs fast' in ERR and max(ERR.values())<1e-8
    poem=m.generate('~',80,temperature=.85,seed=20261227);Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('Ritual stock seed 20261227',json.dumps(poem,ensure_ascii=False))
    for f in ('poem.txt','cells.tsv','frames.tsv','benchmarks.tsv'):log('artifact',f,digest(f))
    pins('end');log('GATES PASS',clock())

if __name__=='__main__':
    prior=Path('output.txt')
    if prior.exists() and 'Traceback (most recent call last)' in prior.read_text():
        j=1
        while Path(f'stop{j}.log').exists():j+=1
        prior.rename(f'stop{j}.log')
    with open('output.txt','w',encoding='utf8',buffering=1) as stream,redirect_stdout(stream):
        try:run()
        except Exception:
            traceback.print_exc(file=stream);raise
    print('D131 GATES PASS',clock())
