"""D110. Fresh stock pages, fixed-state counterfactuals. Run with dpy from this directory.

No previous run is imported. The incremental writer follows the delayed-key
convention of daughter.py and D27-repl. The *reader* is daughter.forward
itself with a passive capture of the final states. All analysis uses that reader.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, math, copy, hashlib, datetime, time
from dataclasses import dataclass
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path('../../tools').resolve()))
import common
from daughter import rms_norm

WPATH = Path(common.WDIR)/'model.safetensors'
WPIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
RPIN = 'c783757ae584aa6c7930e79f9432501a67c580e8ba52ec415e302e8bd266b3ef'
FIRST, CAL, N, T, TEMP, BATCH = 487319001, 512, 3072, 80, .85, 64
RITUAL = 20261227
CLOCK = time.monotonic()
checks = {}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def line(*s):
    print(*s, file=out, flush=True)

def stamp(*s):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*s,
          'elapsed %.2fs'%(time.monotonic()-CLOCK),flush=True)

def hashes(when):
    stamp(when)
    w, r = sha(WPATH), sha('PREREG.md')
    line(when, 'weights sha256',w,'PREREG.md sha256',r)
    assert w==WPIN and r==RPIN

def verify(name, a, b):
    err = float((a-b).abs().max())
    assert err < 1e-9, (name,err)
    checks[name] = max(err,checks.get(name,0.))

def masked(z):
    # Accept log mass / logits, not probabilities. Never edit z itself.
    s=z/TEMP
    s[...,1]=-torch.inf
    return s.softmax(-1)

def streams(first, n):
    return [torch.Generator().manual_seed(first+i) for i in range(n)]

def draw(p, rng):
    return torch.cat([torch.multinomial(u,1,generator=r) for u,r in zip(p,rng)])

class Writer:
    """Incremental stock sampler for proposing paths, always checked by full replay."""
    def __init__(self,m):
        self.m=m
        W=m.W
        self.pack=[]
        for l in range(2):
            names=[f'layers.{l}.heads.{i}.' for i in range(2)]
            inp=torch.cat([W[p+s] for p in names for s in 'qkv']).T.contiguous()
            proj=torch.cat([W[p+'o'] for p in names],1).T.contiguous()
            self.pack.append((inp,proj,W[f'layers.{l}.first'].T,W[f'layers.{l}.second'].T))
        self.head=torch.cat((W['pointer.q'],W['pointer.k'],m.unembed)).T.contiguous()

    def run(self, first, n):
        x=torch.zeros(n,T+1,dtype=torch.long)
        kbuf=torch.empty((5,n,T+1,128)); kbuf[:,:,0,:64]=0
        vbuf=torch.empty((4,n,T,128))
        rng=streams(first,n)
        def score(h,idx,Q,K,t):
            kbuf[h,:,t+1,:64]=K[:,:64]
            kbuf[h,:,t,64:]=K[:,64:]
            a=torch.bmm(Q.unsqueeze(1),kbuf[h,:,:t+1].transpose(1,2)).squeeze(1)
            return a/math.sqrt(128)+self.m.W[f'position.{idx}'][t,:t+1]
        for t in range(T):
            u=self.m.embed[x[:,t]]
            for l,(inp,proj,ff1,ff2) in enumerate(self.pack):
                h=(rms_norm(u)@inp).split(128,dim=1)
                vals=[]
                for i in range(2):
                    j=2*l+i
                    q,k,v=h[i*3:i*3+3]
                    weights=score(j,i,q,k,t).softmax(1)
                    vbuf[j,:,t]=v
                    vals.append(torch.bmm(weights.unsqueeze(1),vbuf[j,:,:t+1]).squeeze(1))
                u=u+torch.cat(vals,dim=1)@proj
                u=u+(rms_norm(u)@ff1).relu()@ff2
            q,k,words=(rms_norm(u)@self.head).split([128,128,384],dim=1)
            z=score(4,2,q,k,t)
            joint=torch.cat([words+self.m.W['bias'][t],z],dim=1).softmax(1)
            mix=joint[:,:384].scatter_add(1,x[:,:t+1],joint[:,384:])
            x[:,t+1]=draw(masked(mix.log()),rng)
        return x

class Stock:
    def __init__(self,m):
        # Passive observer, return EXACTLY the original scores, including causal mask.
        self.m=copy.copy(m)
        self.off=copy.copy(m)
        def tap(h,name,i):
            z=m._scores(h,name,i)
            if name=='pointer':
                self.h=h
                self.z=z
            return z
        def no_pointer(h,name,i):
            z=m._scores(h,name,i)
            return torch.full_like(z,-torch.inf) if name=='pointer' else z
        self.m._scores=tap
        self.off._scores=no_pointer
        self.orig=m
        self.dot=m.id['。']
        self.clip=self.shift_check=self.tokens=0

    def read(self,seq,first):
        m=self.m; cache={}
        x=seq[:,:T]; n=len(x)
        assert not (seq==1).any() and not x[:,0].any()
        lp=m.forward(x,cache)
        # All steps, full 384-way probabilities for path verification, same generator per poem.
        samp=masked(lp); rng=streams(first,n)
        for step in range(T):
            replay=draw(samp[:,step],rng)
            assert torch.equal(replay,seq[:,step+1]), ('path mismatch',first,step)
        self.tokens+=n*T
        i,t=torch.where(x==self.dot)
        assert t.min()>0
        ids=x[i].clone(); valid=torch.arange(T)<=t[:,None]
        ids[~valid]=self.dot  # no future label can even be mistaken for a candidate mark
        c=cache['copy'][i,t]; g=c.sum(1)
        assert c[~valid].eq(0).all() and g.min()>0 and g.max()<1
        z=self.z[i,t]
        q=c/g[:,None]
        verify('conditional_stock',q,z.softmax(1))
        h=self.h
        words=h[i,t]@m.unembed.T+m.W['bias'][t]
        v=words.softmax(1)
        verify('gate_from_logits',g,(z.logsumexp(1)-words.logsumexp(1)).sigmoid())
        base=v*(1-g[:,None])
        raw=base.scatter_add(1,ids,c)
        verify('raw_recompose',raw,lp[i,t].exp())
        verify('stock_sampler',masked(raw.log()),samp[i,t])
        # Project the delayed half onto the current query, keeping slot 0 a structural zero.
        Q=h[i,t]@m.W['pointer.q'].T
        K=h@m.W['pointer.k'].T
        dot=torch.bmm(K[i,:,:64],Q[:,:64,None]).squeeze(-1)/math.sqrt(128)
        cue=F.pad(dot[:,:-1],(1,0)).masked_fill(~valid,0.)
        # Stock cut-prefix and OFF checks. Select by batch counter, not magnitude.
        r=(37*self.clip+5)%len(i)
        L=int(t[r])+1
        pref=x[i[r:r+1],:L]
        ref={}
        truth=self.orig.forward(pref,ref)[0,-1]
        verify('clipped_stock',truth.exp(),raw[r])
        verify('clipped_slot_mass',ref['copy'][0,-1],c[r,:L])
        verify('clipped_no_pointer',masked(self.off.forward(pref)[0,-1]),masked(words[r]))
        self.clip+=1
        if L>2:
            # Rebuild actual key vectors rather than rotating scalar scores. Check all shifts here.
            kk=K[i[r],:L]; query=Q[r]
            prev=F.pad(kk[:-1,:64],(0,0,1,0)); now=kk[:,64:]
            j=torch.arange(L-1)
            perm=F.pad(1+(j[None,:]-j[:,None])%(L-1),(1,0))
            keys=torch.cat((prev[perm],now[None].expand(L-1,-1,-1)),2)
            direct=keys@query/math.sqrt(128)+m.W['position.2'][L-1,:L]
            by_score=z[r,:L]-cue[r,:L]+cue[r,perm]
            verify('vector_rotation',direct.softmax(1),by_score.softmax(1))
            self.shift_check+=L-2
        return dict(ids=ids,seed=i+first,t=t,g=g,v=v,q=q,z=z,cue=cue,
                    obs=seq[i,t+1].eq(0),pstock=samp[i,t,0])

def paths(m,start,n,tag):
    writer=Writer(m); reader=Stock(m); parts={}; text=[]
    assert n%BATCH==0
    for s in range(start,start+n,BATCH):
        y=writer.run(s,BATCH)
        text.extend(m.decode(row) for row in y.tolist())
        for k,val in reader.read(y,s).items(): parts.setdefault(k,[]).append(val)
        if (s+BATCH-start)%512==0: stamp(tag,s+BATCH-start,'paths stock replayed')
    assert reader.tokens==n*T
    line(tag,'seeds',start,'through',start+n-1,'poems',n,'stock draws replayed',reader.tokens,
         'mismatches 0 clipped checks',reader.clip,'explicit vector nonzero shifts',reader.shift_check)
    # Deterministic, self-delimiting fingerprint of texts in seed order (vocab has no NUL).
    assert all(len(t)==T+1 and '\0' not in t for t in text)
    line(tag,'NUL-joined UTF8 poems digest',hashlib.sha256('\0'.join(text).encode()).hexdigest())
    d={k:torch.cat(parts[k]) for k in parts}
    x=d['ids']; t=d['t']; place=torch.arange(T)
    til=x.eq(0); stop_prev=F.pad(x[:,:-1].eq(m.id['。']),(1,0))
    a=(place*til).max(1).values
    f=til&stop_prev
    internal=at(f,a)
    old=(place*f*(place<a[:,None])).max(1).values
    dep=t-a; E=dep<=5
    assert dep.min()>=1 and dep.max()<=79
    d.update(mark=til,k=til.sum(1),a=a,d=dep,old=old,E=E,Y=E&internal,O=(~E)&internal,
             prompt=E&a.eq(0),X=E&(a>0)&~internal,late=dep>=41)
    assert int(E.sum())==int(d['Y'].sum()+d['prompt'].sum()+d['X'].sum())
    return d

def at(mat,idx):
    return mat.gather(1,idx[:,None]).squeeze(1)

def calibrate(d):
    rows=d['Y']
    k=d['k'][rows]; non=d['t'][rows]+1-k; g=d['g'][rows]
    target=(g*(d['q'][rows]*d['mark'][rows]).sum(1)).mean()
    def val(b):
        w=k*math.exp(b)
        return (g*w/(w+non)).mean()
    lo,hi=-40.,40.
    assert val(lo)<target<val(hi)
    for _ in range(80):
        mid=(lo+hi)/2
        if val(mid)<target: lo=mid
        else: hi=mid
    beta=(lo+hi)/2
    verify('calibration',target,val(beta))
    line('CAL ONLY Y',int(rows.sum()),'target mean raw ~ copy %.9f achieved %.9f beta %.8f uniform ~ multiplier %.6f'%
         (target,val(beta),beta,math.exp(beta)))
    return beta

# Distribution checks use actual sums at the prediction step, not just mean budgets.
def pool(base,g,q,ids):
    assert q.min()>=0
    mass=g.unsqueeze(-1)*q
    verify('raw_budget_all_arms',mass.sum(-1),g)
    mix=base.scatter_add(-1,ids,mass)
    verify('mass_all_arms',mix.sum(-1),1.)
    return mix

def rotation(d,base):
    t=d['t']; pred=torch.empty(len(t),4)
    count=0
    for l in t.unique().tolist():
        L=l+1; j=torch.arange(l)
        # Also compute shift 0 as a negative control on every row, but do not average it in.
        ix=F.pad(1+(j[None,:]-j[:,None])%l,(1,0))
        for sel in torch.where(t==l)[0].split(48):
            ids=d['ids'][sel,:L]; cue=d['cue'][sel,:L]
            z=d['z'][sel,:L]; g=d['g'][sel,None]
            q=((z-cue)[:,None,:]+cue[:,ix]).softmax(2)
            verify('identity_q',q[:,0],d['q'][sel,:L])
            mix=pool(base[sel,None,:].expand(-1,l,-1),g,q,ids[:,None,:].expand_as(q))
            p=masked(mix.log())[:,:,0]
            verify('identity_p',p[:,0],d['pstock'][sel])
            qa=q.gather(2,d['a'][sel,None,None].expand(-1,l,1)).squeeze(2)
            qm=(q*ids[:,None,:].eq(0)).sum(2)
            v=torch.stack((p,qa,qm,mix[:,:,0]),2)
            pred[sel]=v[:,int(l>1):].mean(1)
            count+=len(sel)*(l-1)
    assert count==int((t-1).sum()) and pred.isfinite().all()
    line('R nonzero shifts',count,'t=1 identity rows',int((t==1).sum()),'identity checks',len(t))
    return pred.unbind(1)

ARMS=('stock','U','P','R','tilt')

def score(m,d,beta):
    x=d['ids']; t=d['t']; g=d['g']; v=d['v']; a=d['a']; M=d['mark']
    base=v*(1.-g[:,None]); off=masked(v.log())[:,0]
    cond=d['q']; qa=at(cond,a)
    s={'OFF':off*100,'budget':g,'observed':100*d['obs'].double(),'t':t.double(),
       'K':d['k'].double(),'d':d['d'].double()}
    valid=torch.arange(T)<=t[:,None]
    U=valid.double()/(t+1)[:,None]
    P=m.W['position.2'][t,:T].masked_fill(~valid,-torch.inf).softmax(1)
    d['position']=P
    tilt=(M.double()*beta).exp()*valid
    tilt=tilt/tilt.sum(1,keepdim=True)
    def add(name,p,opening,marks,raw):
        s['p'+name]=100*p
        s['b'+name]=100*(p-off)
        s['a'+name]=opening
        s['m'+name]=marks
        s['loss'+name]=qa-opening
        s['raw'+name]=100*(raw-v[:,0])
        s['copy'+name]=g*marks
        verify('raw_delta_identity',raw-v[:,0],g*(marks-v[:,0]))
    for name,q in (('stock',cond),('U',U),('P',P),('tilt',tilt)):
        assert q[~valid].eq(0).all()
        mix=pool(base,g,q,x)
        p=masked(mix.log())[:,0]
        if name=='stock': verify('full_read_stock',p,d['pstock'])
        add(name,p,at(q,a),(q*M).sum(1),mix[:,0])
        if name=='tilt':
            # Same total on tilde; deliberately remove all access to the latest internal one.
            other=M&(torch.arange(T)<a[:,None])
            n=other.sum(1).clamp_min(1)
            qalt=torch.where(M&(a>0)[:,None],other.double()*(s['mtilt']/n)[:,None],q)
            mix2=pool(base,g,qalt,x); p2=masked(mix2.log())
            verify('tilt_older_only_raw',mix2,mix)
            verify('tilt_older_only_sampler',p2,masked(mix.log()))
            assert at(qalt,a)[a>0].eq(0.).all()
            s['older_only_a']=at(qalt,a)
            s['older_only_B']=100*(p2[:,0]-off)
        del mix
    stamp('starting R')
    add('R',*rotation(d,base))
    stamp('finished R')
    return s

@dataclass
class Est:
    mu: float
    infl: torch.Tensor
    def __sub__(self,other): return Est(self.mu-other.mu,self.infl-other.infl)
    def interval(self):
        half=1.959963984540054*math.sqrt(float(self.infl.square().sum())*N/(N-1))
        return self.mu-half,self.mu+half
    def pos(self,bar=0.): return self.interval()[0]>bar
    def neg(self): return self.interval()[1]<0.
    def ci(self,digits=4):
        lo,hi=self.interval()
        return f'{self.mu:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'

# Sandwich influences for prefix means. A stratum gets one common, fixed weight in both groups.
def stats(seeds,cols,cell=None,w=None):
    idx=seeds-(FIRST+CAL)
    assert len(idx)>0 and idx.min()>=0 and idx.max()<N
    if cell is None:
        cell=torch.zeros_like(idx); w=torch.ones(1)
    num=torch.bincount(cell,minlength=len(w)).double()
    assert (num[w>0]>0).all()
    verify('sum_design_weights',w.sum(),1.)
    d=num.clamp_min(1)
    x=torch.stack(list(cols.values()),dim=1).double()
    mus=torch.zeros(len(w),x.shape[1]).index_add_(0,cell,x)/d[:,None]
    inf=(x-mus[cell])*(w/d)[cell,None]
    cluster=torch.zeros(N,x.shape[1]).index_add_(0,idx,inf)
    verify('cluster_influences_centered',cluster.sum(0),0.)
    return {k:Est(float(u),r) for k,u,r in zip(cols,w@mus,cluster.T)}

def group(d,s,mask,cell=None,w=None):
    return stats(d['seed'][mask],{k:v[mask] for k,v in s.items()},
                 None if cell is None else cell[mask],w)

def count(d,mask):
    return f'periods {int(mask.sum())} poems {len(d["seed"][mask].unique())}'

def table(tag,d,s,mask,cell=None,w=None):
    line('')
    if not mask.any():
        line(tag,'no rows'); return None
    u=group(d,s,mask,cell,w)
    line(tag,count(d,mask),'t %.4f K %.4f depth %.4f gate %.5f OFF %.4f%% observed %.4f%%'%
         tuple(u[col].mu for col in ['t','K','d','budget','OFF','observed']))
    line('reader | P(~)% | B pp [95%] | raw B pp | q_open | q_any~ | g*q_any~ | stock minus q_open [95%]')
    for a in ARMS:
        line(tag,a,'%.4f%%'%u['p'+a].mu,u['b'+a].ci(),
             '%+.4f %.5f %.5f %.5f'%tuple(u[k+a].mu for k in ['raw','a','m','copy']),u['loss'+a].ci(5))
    line(tag,'older-only tilt conditional at a %.5f B'%u['older_only_a'].mu,u['older_only_B'].ci())
    return u

def reversal(tag,u):
    flags=[]
    for arm in ['U','P','R']:
        gate=u['loss'+arm].pos(.05)
        verdict='WEAK' if not gate else ('REVERSED' if u['bstock'].pos() and u['b'+arm].neg() else
                ('RETAINED' if u['bstock'].pos() and u['b'+arm].pos() else 'UNRESOLVED'))
        flags.append(verdict)
        line('A',tag,arm,'sensitivity',gate,verdict,'paired stock minus arm pp',(u['bstock']-u['b'+arm]).ci())
    return flags

def matches(tag,d,s,low):
    Y=d['Y']; O=d['O']&(d['d']>=low)
    # Base T+1 makes (t,K) -> cell injective. Match early and older exactly.
    codes=d['t']*(T+1)+d['k']
    unique,ix=codes.unique(return_inverse=True)
    ny=torch.bincount(ix[Y],minlength=len(unique)); no=torch.bincount(ix[O],minlength=len(unique))
    eligible=(ny>=4)&(no>=4)
    y=Y&eligible[ix]; o=O&eligible[ix]
    ncell=int(eligible.sum())
    enough=ncell>=25 and min(int(y.sum()),int(o.sum()))>=500
    line('\n',tag,'exact t,K overlap d>=',low,'cells',ncell,'eligible power',enough,
         'Y %d/%d O %d/%d'%(int(y.sum()),int(Y.sum()),int(o.sum()),int(O.sum())))
    if not ncell: return False,False,None
    w=eligible.double()*ny*no/(ny+no).clamp_min(1); w/=w.sum()
    for arm,n in ((y,ny),(o,no)):
        check=torch.bincount(ix[arm],weights=(w/n.clamp_min(1))[ix[arm]],minlength=len(w))
        verify('exact_balance_joint_t_K',check,w)
    with open(tag+'-cells.tsv','w') as fp:
        print('t\tK\tnY\tnO\tweight',file=fp)
        for r in torch.where(eligible)[0].tolist():
            tt,k=divmod(int(unique[r]),T+1)
            print(tt,k,int(ny[r]),int(no[r]),'%.15g'%w[r],sep='\t',file=fp)
    a=table(tag+'-Y',d,s,y,ix,w); b=table(tag+'-O',d,s,o,ix,w)
    for item in ['t','K']:
        verify('paired_means_'+item,torch.tensor(a[item].mu),b[item].mu)
    gap={arm:a['b'+arm]-b['b'+arm] for arm in ARMS}
    for arm in ARMS:
        line(tag,'Y-O',arm,'B pp',gap[arm].ci(),'q_open',(a['a'+arm]-b['a'+arm]).ci(5),
             'stock B gap minus this gap pp',(gap['stock']-gap[arm]).ci())
    pref=a['lossP']-b['lossP']
    good=enough and a['bstock'].pos() and b['bstock'].neg() and pref.pos()
    line(tag,'B stock excess over position at opening Y minus O',pref.ci(5),'conjunction',good)
    return good,enough,(gap['stock']-gap['tilt'])

def swap(m,d,s):
    # Selection is geometric/lexical only. Never look up weights to choose a donor or sham.
    x=d['ids']; axis=torch.arange(T); a=d['a']
    han=torch.tensor([len(ch)==1 and '\u4e00'<=ch<='\u9fff' for ch in m.vocab])[x]
    assert not han[:,0].any()
    donors=han&F.pad(han[:,:-1],(1,0))
    dist=(axis-a[:,None]).abs()
    b=dist.masked_fill(~donors,T+1).argmin(1)
    other=han&(x!=at(x,b)[:,None])
    j=dist.masked_fill(~other,T+1).argmin(1)
    has=donors.any(1); hasother=other.any(1)
    keep=d['Y']&has&hasother
    line('\nC swap inventory Y',int(d['Y'].sum()),'no donor',int((d['Y']&~has).sum()),
         'donor but no other Han',int((d['Y']&has&~hasother).sum()),'full',int(keep.sum()),
         'without prior 。~ on full',int((keep&(d['old']==0)).sum()))
    outcomes=[]
    for tag,mask,need in [('C-main',keep,500),('C-prior',keep&(d['old']>0),300)]:
        ok=int(mask.sum())>=need
        if not mask.any():
            line(tag,'empty'); outcomes.append((False,False,None)); continue
        i=torch.where(mask)[0]; rows=torch.arange(len(i))
        L=a[i]; D=b[i]; J=j[i]; A=x[i]; q=d['q'][i]; p=d['position'][i]
        g=d['g'][i]; base=(1-g[:,None])*d['v'][i]
        assert (L>0).all() and at(A,L).eq(0).all() and at(donors[i],D).all()
        assert at(A,D).ne(at(A,J)).all() and at(han[i],J).all()
        original=pool(base,g,q,A)
        cols={'stock':s['bstock'][i],'q_a':at(q,L),'q_b':at(q,D),'q_drop':at(q,L)-at(q,D),
              'lag_diff':(D-L).abs(),'q_pos_drop':at(p,L)-at(p,D)}
        shams={'prompt':torch.zeros_like(L),'Han':J}
        if tag=='C-prior': shams['prior']=d['old'][i]
        for name,u in {'swap':L,**shams}.items():
            assert (u!=D).all()
            if name!='Han': assert at(A,u).eq(0).all()
            ids=A.clone(); ids[rows,u]=at(A,D); ids[rows,D]=at(A,u)
            mix=pool(base,g,q,ids)
            expect=(at(q,u)-at(q,D))*g*(name!='Han')
            verify('swap_raw_mark_loss',original[:,0]-mix[:,0],expect)
            # Evaluate after label collision and sampler temperature, even for Han-Han.
            effect=100*masked(mix.log())[:,0]-s['OFF'][i]
            cols[name]=effect
            cols['q_'+name]=at(q,u)
            if name=='prior':
                cols['q_prior_margin']=at(q,L)-at(q,u)
                cols['p_prior_margin']=at(p,L)-at(p,u)
                cols['excess']=cols['q_prior_margin']-cols['p_prior_margin']
        r=stats(d['seed'][i],cols)
        line(tag,count(d,mask),'min',need,'enough',ok)
        for name,val in r.items(): line(tag,name,val.ci(5))
        positive=(cols['stock']>0)
        for name in ['swap',*shams]:
            lost=int((positive&(cols[name]<=0)).sum()); total=int(positive.sum())
            line(tag,name,'individual positives lost %d/%d = %.3f%%'%(lost,total,100*lost/max(total,1)),
                 'stock minus arm pp',(r['stock']-r[name]).ci())
            if name!='swap': line(tag,name,'minus swap pp',(r[name]-r['swap']).ci())
        gate=r['q_drop'].pos(.05)
        req=['prompt','Han'] if tag=='C-main' else ['prior']
        good=ok and gate and r['stock'].pos() and r['swap'].neg() and all(
            r[name].pos() and (r[name]-r['swap']).pos() for name in req)
        if tag=='C-prior': good=good and r['excess'].pos()
        line(tag,'q_a-q_b sensitivity',gate,'conjunction',good)
        outcomes.append((good,ok and gate,r))
    return outcomes

def report(m,d,s):
    line('\nTEST ONLY periods',len(d['t']),'E d=1..5; Y last 。~; X other internal; O last 。~ d=6..79; late d=41..79 all')
    line('U=uniform P=position.2 R=predecessor-rotated tilt=uniform+~. All destinations include prompt and current.')
    line('B = reader minus OFF at 0.85 in pp; raw B = T=1 before mask. q conditional on copy. Marginal 95% paired cluster intervals.')
    line('Age breakdown: depth | prompt-only | Y | X | all early | stock B pp')
    for depth in range(1,6):
        h=d['d'].eq(depth)
        line('depth',depth,*(int((h&d[k]).sum()) for k in ['prompt','Y','X','E']),
             '%+.4f'%s['bstock'][h].mean() if h.any() else 'none')
    results={}
    for label in ['E','prompt','Y','X','O','late']:
        results[label]=table(label,d,s,d[label])
    ae=reversal('E',results['E']); ay=reversal('Y',results['Y'])
    A=all(x=='REVERSED' for x in ae+ay)
    B,enough,tiltgap=matches('matched',d,s,6)
    matches('strict',d,s,41)
    C1,C2=swap(m,d,s)
    y=results['Y']
    line('\nD calibrated tilt test Y B pp',y['btilt'].ci(),'stock minus tilt pp',(y['bstock']-y['btilt']).ci(),
         'conditional q_open loss',y['losstilt'].ci(5))
    if tiltgap is not None: line('D matched stock gap minus tilt gap pp',tiltgap.ci(),'positive',tiltgap.pos())
    line('A all 6 reversal + sensitivity gates',A,'B',B,'C-main',C1[0],'C-prior',C2[0])
    stock=results['E']['bstock']; main=C1[2]
    if A and B and C1[0] and C2[0]: verdict='SUPPORTED'
    elif stock.neg() or (all(x=='RETAINED' for x in ae+ay) and C1[1] and main['swap'].pos()): verdict='REFUTED'
    elif (stock.pos() and 'REVERSED' in ae) or (y['bstock'].pos() and 'REVERSED' in ay) or (
            C1[1] and main['stock'].pos() and main['swap'].neg()): verdict='PARTIALLY SUPPORTED'
    else: verdict='INCONCLUSIVE'
    line('D110 registered verdict for native routing:',verdict)
    line('power flags match, main, prior',enough,C1[1],C2[1],'; C flags include delivered-loss sensitivity')

@torch.inference_mode()
def main():
    hashes('START')
    torch.set_default_dtype(torch.float64)
    m=common.load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    assert m.id['~']==0 and m.id['＊']==1 and len(m.vocab)==384 and m.c['width']==128
    line('D110 Daughter EIM-1 follow-up to D27-repl, CPU float64, threads',torch.get_num_threads(),
         'nice',os.nice(0),'torch',torch.__version__)
    line('daughter.py sha256',sha(Path(common.ROOT)/'daughter.py'),'analyze.py sha256',sha('analyze.py'))
    line('Bare ~ then',T,'draws, mask ＊, T',TEMP,'after pooling; raw budget g per period. Sensitivity bar 0.05.')
    beta=calibrate(paths(m,FIRST,CAL,'calibration'))
    d=paths(m,FIRST+CAL,N,'test')
    s=score(m,d,beta)
    report(m,d,s)
    poem=m.generate('~',80,temperature=.85,seed=RITUAL)
    Path('poem.txt').write_text(poem+'\n')
    line('Separate ritual seed',RITUAL,'poem.txt sha256',sha('poem.txt'))
    for k,v in sorted(checks.items()): line('max error',k,'%.4e'%v)
    assert max(checks.values())<1e-9
    hashes('END')
    line('ALL NUMERICAL GATES PASS tolerance 1e-9; files weights and PREREG hashes unchanged.')
    stamp('done')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out:
        main()
