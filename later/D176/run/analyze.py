"""D176. In this directory run campaign dpy prepare.py once, then dpy analyze.py.
No training, no weight writes. Signed changes are always removed minus intact.
Raw probabilities, not the T=.85 sampler. See PREREG.md for decisions.
"""
import sys
sys.dont_write_bytecode=True
import copy, csv, gzip, itertools, json, traceback
from pathlib import Path
from collections import Counter, defaultdict
from prepare import ROOT, OLD, PERSON, TRIPLE, START, N, BATCH, sha, pins, model

BS,SEED=5000,1761227
WID=80

def dump(name,headers,rows):
    with open(name,'w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp,delimiter='\t',lineterminator='\n'); w.writerow(headers); w.writerows(rows)
    log('ledger',name,'sha256',sha(name))

def control_sites():
    with open(OLD/'prefixes.tsv',encoding='utf8',newline='') as fp:
        return [(int(x['seed']),int(x['position']),json.loads(x['prefix_JSON'])) for x in csv.DictReader(fp,delimiter='\t') if int(x['primary'])]

def new_sites(m,meta):
    n=meta['count']; assert 0<n<=N and n%BATCH==0
    hits=[]; last=0
    with gzip.open('poems.jsonl.gz','rt',encoding='utf8') as fp:
        for i,line in enumerate(fp):
            seed,s=json.loads(line)
            assert seed==START+i and len(s)==81 and s[0]=='~' and 1 not in m.encode(s)
            k=s.find('疼')
            if k==80: last+=1
            if 0<k<80: hits.append((seed,k,s[:k+1]))
    assert i+1==n
    log('FRESH', 'COMPLETE' if n==N else 'PARTIAL',n,'stock poems; with 疼',len(hits)+last,'excluded first at 80',last,'retained first hits 1..79',len(hits),'unique prefix spellings',len(set(s for _,_,s in hits)))
    log('Fresh seed overlap with D109 primary',len(set(x[0] for x in hits)&set(x[0] for x in control_sites())), 'prefix spelling overlap',len(set(x[2] for x in hits)&set(x[2] for x in control_sites())))
    return hits

def maxerr(*xs):return max(float(x.abs().max()) for x in xs)

def edited(m):
    j=m.id['疼']; w=m.W; d=w['descriptors']; mask=d[:96,j]>d[:96].amin(1)
    assert mask.nonzero().flatten().tolist()==[10,11,31,45,79,87]
    card=d[:,j].clone(); card[list(TRIPLE)]=d[list(TRIPLE)].amin(1)
    assert (d[:,j]!=card).nonzero().flatten().tolist()==list(TRIPLE)
    mod=copy.copy(m); mod.embed=m.embed.clone()
    mod.embed[j]=w['input.word'][:,j]+w['input.meaning']@card
    assert ((mod.embed!=m.embed).any(1)).nonzero().flatten().tolist()==[j]
    assert mod.W is m.W and mod.unembed is m.unembed
    no=copy.copy(m); no.embed=m.embed.clone()
    no.embed[j]=w['input.word'][:,j]+w['input.meaning']@d[:,j]
    err=maxerr(no.embed-m.embed); assert err<1.e-10
    log('Edit input 疼 only, rows',','.join(map(str,TRIPLE)),'old',d[list(TRIPLE),j].tolist(),'new (minima)',card[list(TRIPLE)].tolist(),'no-cut input error',err)
    log('PERSON',PERSON,'tokens',len(PERSON),'raw temperature 1 including ＊. All changes edit minus intact. OFF = renormalized vocabulary.')
    return m,mod

def encoded(m,hits):
    ids=t.zeros((len(hits),WID),dtype=t.long)
    for i,(seed,k,s) in enumerate(hits):
        assert 1<=k<80 and len(s)==k+1 and s.count('疼')==1 and s[-1]=='疼' and s[0]=='~' and 1 not in m.encode(s)
        ids[i,:k+1]=t.tensor(m.encode(s))
    pos=t.tensor([k for _,k,_ in hits]); assert (ids[t.arange(len(hits)),pos]==m.id['疼']).all()
    assert ((ids==m.id['疼']).sum(1)==1).all()
    return ids,pos

def capture(m,ids,pos):
    # A transparent tap at the pointer call; stock still makes ALL predictions.
    view=copy.copy(m); state=[]
    def tap(h,name,idx):
        if name=='pointer':state.append(h)
        return m._scores(h,name,idx)
    view._scores=tap; cache={}; at=(t.arange(len(pos)),pos)
    on=view.forward(ids,cache)[at].exp(); slots=cache['copy'][at]
    assert len(state)==1
    return state[0],on,slots

def obtain(mods,ids,pos):
    # Project the captured states. First 64 coordinates of a pointer KEY come
    # from the previous state; the content id at that slot is NOT delayed.
    n,L=ids.shape; w=mods[0].W; width=mods[0].c['width']; half=width//2
    logits=[t.zeros(n,len(mods[0].vocab)) for _ in mods]; endpoint=[t.empty_like(x) for x in logits]
    slot=[t.zeros(n,L) for _ in mods]; S={ij:t.full((n,L),-t.inf) for ij in itertools.product(range(2),repeat=2)}
    mixed=[t.full((n,L),-t.inf) for _ in (0,1)]; unchanged=0.
    for ix in pos.argsort().split(24):
        u=pos[ix]; limit=int(u.max())+1; at=(t.arange(len(ix)),u)
        Q=[]; K=[]; past=t.arange(limit)[None,:]<u[:,None]; future=t.arange(limit)[None,:]>u[:,None]
        for j,m in enumerate(mods):
            h,on,cs=capture(m,ids[ix,:limit],u)
            endpoint[j][ix]=on; slot[j][ix,:limit]=cs
            logits[j][ix]=h[at]@m.unembed.T+w['bias'][u]
            Q.append(h[at]@w['pointer.q'].T)
            key=h@w['pointer.k'].T
            key[:,:, :half]=t.nn.functional.pad(key[:,:-1,:half],(0,0,1,0))
            K.append(key)
        unchanged=max(unchanged,maxerr((K[0]-K[1])[past],(K[0][at]-K[1][at])[:,:half]))
        def scores(q,k):
            z=(q[:,None,:]*k).sum(2)/(width**.5)+w['position.2'][u,:limit]
            return z.masked_fill(future,-t.inf)
        for j,k in S:
            key=K[0].clone(); key[at]=K[k][at]
            S[j,k][ix,:limit]=scores(Q[j],key)
        # Hybrids for earlier-only predecessor vs target half diagnosis, intact K.
        for j in range(2):
            mixed[j][ix,:limit]=scores(t.cat([Q[j][:,:half],Q[1-j][:,half:]],1),K[0])
    log('key check: prior keys and delayed half of current key, max abs',unchanged);assert unchanged<1e-10
    return logits,S,mixed,endpoint,slot

def group(x,person):return t.cat((x,x[:,person].sum(1,keepdim=True)),1)

def check_patches(mods,ids,pos,pp,vv):
    # Independent spot check: inject the two last hidden states at query and
    # key projection time in the actual forward. Also suppress slots entirely.
    ii=pos.argsort()[t.linspace(0,len(pos)-1,9).round().long().unique()]
    x=ids[ii]; u=pos[ii]; at=(t.arange(len(u)),u); h=[capture(m,x,u)[0] for m in mods]
    err=off=0.
    for a,m in enumerate(mods):
        view=copy.copy(m)
        def suppress(z,name,index):
            raw=m._scores(z,name,index)
            return t.full_like(raw,-t.inf) if name=='pointer' else raw
        view._scores=suppress
        off=max(off,maxerr(view.forward(x)[at].exp()-vv[a][ii,:-1]))
        for q,k in itertools.product((0,1),repeat=2):
            def graft(z,name,index):
                if name!='pointer':return m._scores(z,name,index)
                w=m.W; hh=z.clone();hh[at]=h[k][at]
                kk=hh@w['pointer.k'].T
                hh=z.clone();hh[at]=h[q][at];qq=hh@w['pointer.q'].T
                mid=kk.size(2)//2
                kk=t.cat([t.nn.functional.pad(kk[:,:-1,:mid],(0,0,1,0)),kk[:,:,mid:]],2)
                scores=(qq@kk.transpose(1,2))/(kk.size(2)**.5)+w['position.2'][:z.size(1),:z.size(1)]
                return scores.masked_fill(~t.ones(scores.shape[-2:],dtype=t.bool).tril(),-t.inf)
            view._scores=graft
            err=max(err,maxerr(view.forward(x)[at].exp()-pp[a,q,k][ii,:-1]))
    log('spot checks',len(ii),'pages x 8 grafted forward patches max prob error',f'{err:.3g}','explicit pointer OFF error',f'{off:.3g}');assert max(err,off)<1e-10

def split(v0,v1,g0,g1,r0,r1):
    # Inputs in probabilities, optional token-sets appended to the vector.
    v=(v0+v1)/2;g=(g0+g1)/2;r=(r0+r1)/2
    p0=(1-g0)*v0+g0*r0;p1=(1-g1)*v1+g1*r1
    dv=100*(v1-v0); dp=100*(p1-p0)
    V=(1-g)*dv; G=100*(r-v)*(g1-g0); T=100*g*(r1-r0); D=-g*dv
    l1=(-dp).clamp_min(0);l0=(-dv).clamp_min(0)
    slope=t.where(dp==dv,-(dv<0).double(),(l1-l0)/(dp-dv))
    assert t.isfinite(slope).all() and float(slope.min())>=-1.0000001 and float(slope.max())<=0
    b=dict(p0=p0*100,p1=p1*100,v0=v0*100,v1=v1*100,r0=r0*100,r1=r1*100,
           dp=dp,dv=dv,dr=100*(r1-r0),V=V,G=G,T=T,dilution=D,extra=dp-dv,
           lossON=l1,lossOFF=l0,gainON=dp.clamp_min(0),gainOFF=dv.clamp_min(0),
           grossExtra=l1-l0,grossD=slope*D,grossG=slope*G,grossT=slope*T)
    err=maxerr(dp-V-G-T,dp-dv-D-G-T,l1-l0-slope*D-slope*G-slope*T)
    assert err<1e-8
    return b,err

def known_answers():
    v=t.tensor([[.25,.75]]);r=t.tensor([[.75,.25]]);g=t.tensor([[.4]])
    for key,args,ans in [('zero',(v,v,g,g,r,r),0),('V',(v,v.flip(1),g,g,r,r),30),('G',(v,v,g,g+.2,r,r),10),('T',(v,v,g,g,r,r.flip(1)),-20)]:
        b,_=split(*args);assert abs(float(b['dp'][0,0])-ans)<1e-10
        for k in 'VGT':assert abs(float(b[k][0,0])-(ans if k==key else 0))<1e-10
    b,_=split(v,v.flip(1),g,g,r,r.flip(1));assert (b['dp']*b['dv']>0).all()
    b,_=split(v,v.flip(1),1-g,1-g,r,r.flip(1));assert (b['dp']*b['dv']<0).all()
    # The prior case left a slope strictly inside [-1,0].
    assert (b['grossExtra']!=0).all()
    log('known answers PASS zero, V only, G only, T only, gross sign crossing')

def shapley(values):
    dim=len(next(iter(values))); out=[t.zeros_like(next(iter(values.values()))) for _ in range(dim)]
    orders=list(itertools.permutations(range(dim)))
    for order in orders:
        idx=[0]*dim; prev=values[tuple(idx)]
        for i in order:
            idx[i]=1; x=values[tuple(idx)]; out[i]+=(x-prev)/len(orders);prev=x
    return out

def evaluate(mods,hits,label):
    log('===',label,'n',len(hits),'===')
    m=mods[0]; ids,pos=encoded(m,hits); person=m.encode(PERSON);width=len(m.vocab)
    assert len(set(person))==len(PERSON)
    logits,S,mixed,endpoints,slots=obtain(mods,ids,pos)
    Vlog=[u.logsumexp(1,keepdim=True) for u in logits]
    v=[group(u.softmax(1),person) for u in logits]
    A={k:s.logsumexp(1,keepdim=True) for k,s in S.items()}
    def aggregate(x):return group(t.zeros(len(pos),width).scatter_add_(1,ids,x),person)
    r={k:aggregate(s.softmax(1)) for k,s in S.items()}
    g={};p={};err=0.
    for a,q,k in itertools.product((0,1),repeat=3):
        j=(a,q,k); gg=g[j]=(A[q,k]-Vlog[a]).sigmoid(); y=p[j]=(1-gg)*v[a]+gg*r[q,k]
        joint=t.cat([logits[a],S[q,k]],1).softmax(1)
        err=max(err,maxerr(y[:,:-1]-joint[:,:width].scatter_add(1,ids,joint[:,width:]),
                            y[:,:-1].sum(1)-1,gg-joint[:,width:].sum(1,keepdim=True),
                            r[q,k][:,:-1].sum(1)-1,v[a][:,:-1].sum(1)-1))
        if a==q==k:err=max(err,maxerr(y[:,:-1]-endpoints[a],gg*S[q,k].softmax(1)-slots[a]))
    log('full forward and slot reconstruction, masses and joint softmax max prob error',f'{err:.5g}')
    assert err<1e-10
    check_patches(mods,ids,pos,p,v)
    g0,g1=g[0,0,0],g[1,1,1]; r0,r1=r[0,0],r[1,1]
    b,err=split(v[0],v[1],g0,g1,r0,r1)
    mean_g=(g0+g1)/2; leverage=(r0+r1-v[0]-v[1])/2
    gate=dict(g0=g0,g1=g1,dg=g1-g0)
    for k,x in zip('VQK',shapley(g)):
        gate['dg'+k]=x; b['G'+k]=100*leverage*x
    for k,x in zip('QK',shapley(r)):b['T'+k]=100*mean_g*x
    for key,pr in p.items():b['patch'+''.join(map(str,key))]=100*(pr-p[0,0,0])
    for i,k in enumerate('VQK'):
        idx=[1,1,1]; idx[i]=0; b['restore'+k]=100*(p[tuple(idx)]-p[1,1,1])
    for k,x in zip('VQK',shapley(p)):b['total'+k]=100*x
    # Split choice of earlier source from the self slot. Valid also for 疼.
    prior=t.arange(ids.shape[1])[None,:]<pos[:,None]; own=~prior
    selfid=t.tensor([m.id['疼']]); selfmask=t.zeros(1,width+1);selfmask[:,selfid]=1
    ss=[s.softmax(1).gather(1,pos[:,None]) for s in (S[0,0],S[1,1])]
    def earlier(s):return aggregate(s.masked_fill(own,-t.inf).softmax(1))
    e0,e1=earlier(S[0,0]),earlier(S[1,1]); E={(0,0):e0,(1,1):e1,(1,0):earlier(mixed[1]),(0,1):earlier(mixed[0])}
    prev_lev=100*mean_g*(1-(ss[0]+ss[1])/2)
    b['Tearlier']=prev_lev*(e1-e0);b['Tself']=100*mean_g*(ss[1]-ss[0])*(selfmask-(e1+e0)/2)
    for name,x in zip(('TpredHalf','TtargetHalf'),shapley(E)):b[name]=prev_lev*x
    b['earlier0']=100*e0;b['earlier1']=100*e1
    gate.update(self0=ss[0],self1=ss[1])
    err=max(err,maxerr((b['G']-b['GV']-b['GQ']-b['GK']),b['T']-b['TQ']-b['TK'],
                       b['T']-b['Tearlier']-b['Tself'],b['Tearlier']-b['TpredHalf']-b['TtargetHalf'],
                       b['dp']-b['totalV']-b['totalQ']-b['totalK'],100*(g1-g0-gate['dgV']-gate['dgQ']-gate['dgK']),
                       b['dp']-b['patch111'],b['patch000'],b['dp'][:,:-1].sum(1)))
    for key in ('V','G','T','dp','dv','extra','TQ','TK','Tearlier','Tself'):
        err=max(err,maxerr(b[key][:,person].sum(1)-b[key][:,-1],b[key][:,:-1].sum(1)))
    assert err<1e-8
    log('all-token and PERSON identities, exact patches and decompositions PASS max error pp',f'{err:.5g}')
    # The score sum for a token is the sum of exp(raw score) at all its slots.
    # Zero for absent tokens is undefined in log space; only compare present ones.
    assert t.equal(r0>0,r1>0)
    b['dLogSlot']=t.where(r0>0,r1.log()-r0.log()+A[1,1]-A[0,0],t.nan)
    b['dLogR']=t.where(r0>0,r1.log()-r0.log(),t.nan)
    aux={k:100*x.flatten() for k,x in gate.items()}
    aux['dLogV']=(Vlog[1]-Vlog[0]).flatten();aux['dLogC']=(A[1,1]-A[0,0]).flatten()
    for label0,earlier_only in (('slot',False),('oldslot',True)):
        for j in (0,1):
            sc=S[j,j].masked_fill(own,-t.inf) if earlier_only else S[j,j]
            idx=sc.argmax(1)
            aux[label0+str(j)]=idx
            aux[label0+'id'+str(j)]=ids.gather(1,idx[:,None]).flatten()
        for suffix in ('','id'):
            l=label0+suffix;aux[l+'flip']=aux[l+'0']!=aux[l+'1']
    assert (b['T'][t.tensor(['。' not in s for _,_,s in hits]),m.id['。']]==0).all()
    assert (b['TK'].isfinite()).all()
    return b,aux

def calibrate(m,b):
    assert len(b['dp'])==241
    on,off=[f"{b[k][:,m.id['。']].mean():.4f}" for k in ('lossON','lossOFF')]
    son,soff=[f"{b[k][:,-1].mean():+.3f}" for k in ('dp','dv')]
    log('D109 calibration only: 。 gross ON OFF',on,off,'pp; PERSON signed ON OFF',son,soff,'pp')
    assert (on,off,son,soff)==('1.2252','0.6630','+0.748','+0.109')
    log('D109 calibration PASS; not in new estimates')

# Bootstrap entire rows, with identical draws across the columns of each panel.
# Reinitialize deterministically per panel: separate panels are not differenced.
def boot(data):
    names=list(data); X=t.stack([data[k].double() for k in names],1)
    n=len(X); assert X.ndim==2 and n>0 and t.isfinite(X).all()
    gen=t.Generator().manual_seed(SEED)
    idx=t.randint(n,(BS,n),generator=gen)
    w=t.zeros(BS,n).scatter_add_(1,idx,t.ones_like(idx,dtype=t.float64))
    out=t.cat([X.mean(0,keepdim=True),w@X/n],0)
    return dict(zip(names,out.unbind(1)))

def interval(x):return t.quantile(x[1:],t.tensor([.025,.975])).tolist()
def fmt(x):
    lo,hi=interval(x);return f'{x[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]'

def bars(name,d):
    for k,y in d.items():log(name,k,fmt(y))

def col(b,j,mask,keys=None):
    return {k:b[k][mask,j] for k in (keys if keys is not None else b)}

CORE='p0 p1 v0 v1 r0 r1 dp V G T dv dilution extra dr lossON lossOFF gainON gainOFF grossExtra grossD grossG grossT'.split()
MECH='GV GQ GK TQ TK Tself Tearlier TpredHalf TtargetHalf earlier0 earlier1 totalV totalQ totalK patch000 patch100 patch010 patch001 patch011 patch110 patch101 patch111 restoreV restoreQ restoreK'.split()

def decision(b,n):
    extra=interval(b['extra']);gross=interval(b['grossExtra'])
    if n<250:return 'INCONCLUSIVE (size)'
    if extra[0]>0 or gross[1]<0:return 'REFUTED (direction)'
    if extra[1]<0 and gross[0]>0:
        if interval(b['targetOverGate'])[0]>0:return 'SUPPORTED (retargeting)'
        if interval(b['gateOverTarget'])[0]>0:return 'REFUTED (gate)'
    return 'INCONCLUSIVE'

def headline(m,hits,b,aux):
    n=len(hits); has=t.tensor(['。' in s for _,_,s in hits]); allx=t.ones(n,dtype=t.bool);dot=m.id['。']
    log('=== Fresh signed results in pp, levels in %; ON=copying, OFF=vocab. Raw temperature 1. 0 intact, 1 edited.')
    log('Bootstrap: paired whole seeds,',BS,'resamples, seed',SEED,'95% percentile, pointwise. Resample disjoint pairs for matched contrasts. No simultaneous coverage.')
    log('dp=V+G+T. extra=dp-dv=dilution+G+T. grossExtra=lossON-lossOFF=grossD+grossG+grossT using secant slope per site.')
    log('GV GQ GK split G; TQ TK split T. Tself + Tearlier = T; TpredHalf + TtargetHalf = Tearlier.')
    log('patch bits in order vocab logits, query, current key (1=edited): change from intact. restoreX = change from all edited when X alone restored. totalX is all-order attribution of dp.')
    log('r, self = conditional on copying, earlier additionally excludes self. dLogV,dLogC,dLogSlot,dLogR in natural log units.')
    gatekeys='g0 g1 dg dgV dgQ dgK self0 self1 dLogV dLogC'.split()
    for name,mask in [('ALL',allx),('PRIOR',has),('NONE',~has)]:
        if not mask.any():log('empty',name);continue
        idx=t.tensor([k for _,k,_ in hits]);cnt=t.tensor([s.count('。') for _,_,s in hits])
        log('STRATUM',name,'n',int(mask.sum()),'mean position',f'{idx[mask].double().mean():.4f}','mean prior 。 count',f'{cnt[mask].double().mean():.4f}')
        bars(name+' gate',boot({k:aux[k][mask] for k in gatekeys}))
        log(name,'copy share fell',int((aux['dg'][mask]<0).sum()),'of',int(mask.sum()))
        for j,label in ((dot,'。'),(-1,'PERSON')):
            data=col(b,j,mask,CORE+MECH)
            rr=boot(data);rr['targetOverGate']=-rr['T']-rr['G'].abs();rr['gateOverTarget']=-rr['G']-rr['T'].abs()
            rr['absQueryMinusAbsKey']=rr['TQ'].abs()-rr['TK'].abs()
            rr['negativeTminusAbsG_grossVersion']=rr['grossT']-rr['grossG'].abs()
            bars(name+' '+label,rr)
            log(name,label,'dp<0',int((data['dp']<0).sum()),'T<0',int((data['T']<0).sum()),'G<0',int((data['G']<0).sum()),'n',len(data['dp']))
            if name=='ALL' and label=='。':
                verdict=decision(rr,n)
                log('D176 PRIMARY',verdict,'signed extra',fmt(rr['extra']),'gross excess',fmt(rr['grossExtra']),'-T-|G|',fmt(rr['targetOverGate']),'-G-|T|',fmt(rr['gateOverTarget']))
        if name=='PRIOR':
            bars('PRIOR 。 scores',boot(col(b,dot,mask,['dLogSlot','dLogR'])))
        if name=='NONE':
            log('NONE max abs T for 。',float(b['T'][mask,dot].abs().max()))
            assert (b['T'][mask,dot]==0).all() and (b['r1'][mask,dot]==0).all()
    for c in '你我，？！':
        if c not in m.id:continue
        row=col(b,m.id[c],allx,('p0','p1','dp','dv','V','G','T','extra'))
        bars('descriptive ALL '+c,boot(row))
    # Winners are slot maxima, not maximum aggregate character mass.
    for name,mask in [('ALL',allx),('PRIOR',has)]:
        if not mask.any(): continue
        for which in ('slot','oldslot'):
            id0=aux[which+'id0'];id1=aux[which+'id1']
            log('WIN',name,which,'n',int(mask.sum()),'top label 。 0 1',int((id0[mask]==dot).sum()),int((id1[mask]==dot).sum()),'out',int(((id0[mask]==dot)&(id1[mask]!=dot)).sum()),'in',int(((id0[mask]!=dot)&(id1[mask]==dot)).sum()),'self top 0 1',int((id0[mask]==m.id['疼']).sum()),int((id1[mask]==m.id['疼']).sum()))
            for what in (which,which+'id'):
                flip=aux[what+'flip'][mask];T=b['T'][mask,dot];Tprev=b['Tearlier'][mask,dot];G=b['G'][mask,dot]
                stable=~flip
                z=boot(dict(flipPct=100*flip,stableT=stable*T,flipT=flip*T,stableTearlier=stable*Tprev,flipTearlier=flip*Tprev,stableG=stable*G,flipG=flip*G,absStable=stable*T.abs(),absAll=T.abs()))
                log('WIN',name,what,'switch',int(flip.sum()),'same',int(stable.sum()),'denominator',len(flip),'stable & T<0',int((stable&(T<0)).sum()))
                if (z['absAll']>0).all():z['stableShareAbsT_pct']=100*z['absStable']/z['absAll']
                bars('WIN '+name+' '+what,z)
    return verdict

def available(s):
    z=defaultdict(list)
    for lag,c in enumerate(reversed(s[:-1]),1):z[c].append(lag)
    return {c:(len(ls),ls[0]) for c,ls in z.items()}

def han(c):return '\u4e00'<=c<='\u9fff'

def match_controls(m,hits,avail,sign,within):
    edges=[]
    for i,(seed,k,s) in enumerate(hits):
        if sign not in avail[i]:continue
        count,lag=avail[i][sign]
        if within:
            cand=[(abs(dd-lag),m.id[c],c) for c,(nn,dd) in avail[i].items() if han(c) and nn==count and abs(dd-lag)<=3]
            if cand:edges.append((0,seed,seed,i,i,min(cand)[2]))
        else:
            for j,(other,prefixpos,ss) in enumerate(hits):
                if i==j or abs(prefixpos-k)>12 or lag>prefixpos:continue
                c=ss[-1-lag]
                if han(c) and avail[j][c]==(count,lag):edges.append((abs(k-prefixpos),seed,other,i,j,c))
    used=set(); pairs=[]
    for _,_,_,i,j,c in sorted(edges):
        if i in used or j in used:continue
        used.update([i,j]);pairs.append((i,j,c))
    assert len(used)==len(pairs)*(1 if within else 2)
    return pairs

MATCHKEYS='p0 dp dv G T extra grossExtra r0 dr Tearlier dLogSlot dLogR'.split()

def report_pairs(m,hits,b,avail,sign,kind,pairs,ledger,subset=False):
    if subset:pairs=[(i,j,c) for i,j,c in pairs if avail[i][sign][0]>=2]
    tag=sign+' '+kind+(' count>=2' if subset else ' count>=1')
    if not pairs:log('MATCH',tag,'n 0');return
    n=len(pairs);i,j,token=zip(*pairs);a=t.tensor(i); d=t.tensor(j); h=t.tensor([m.id[c] for c in token])
    info=[];left=m.id[sign]
    for u,v,c in pairs:
        count,lag=avail[u][sign]; n2,l2=avail[v][c];s1,k1,_=hits[u];s2,k2,_=hits[v]
        assert count==n2 and han(c)
        if kind=='across': assert u!=v and lag==l2 and abs(k1-k2)<=12
        else:assert u==v and 0<abs(lag-l2)<=3
        info.append([count,lag,l2,abs(lag-l2),k1,k2,abs(k1-k2)])
        if not subset:ledger.append([kind,sign,c,s1,s2,count,n2,lag,l2,k1,k2]+[float(b[z][r,y]) for z in MATCHKEYS for r,y in ((u,left),(v,m.id[c]))])
    mask=t.tensor(info,dtype=t.float64)
    log('MATCH',tag,'n',n,'eligible sign pages',sum(sign in a for a in avail),'controls',','.join(c+':'+str(k) for c,k in Counter(token).most_common(8)))
    log('BALANCE',tag,'mean count (equal), lag sign/Han/abs diff, position sign/Han/abs diff',*[f'{z:.4f}' for z in mask.mean(0)],'max abs lag/position diff',int(mask[:,3].max()),int(mask[:,6].max()))
    case={k:b[k][a,left] for k in MATCHKEYS};ctrl={k:b[k][d,h] for k in MATCHKEYS}
    diffs=boot({k:case[k]-ctrl[k] for k in case})
    for k in diffs:
        log('PAIR',tag,k,'sign',f'{case[k].mean():+.4f}','Han',f'{ctrl[k].mean():+.4f}','gap',fmt(diffs[k]))
    if sign=='。' and not subset:
        lo,hi=interval(diffs['T']);judge=('INCONCLUSIVE (size)' if n<40 else 'SUPPORTED' if hi<0 else 'REFUTED' if lo>0 else 'INCONCLUSIVE')
        log('Matched T direction',tag,judge,'difference',fmt(diffs['T']))

def nosign_pairs(hits,m,b,aux,avail):
    edges=[]
    for i,(s1,k1,_) in enumerate(hits):
        if '。' not in avail[i]:continue
        for j,(s2,k2,_) in enumerate(hits):
            if '。' in avail[j] or abs(k1-k2)>2:continue
            edges.append((abs(k1-k2),s1,s2,i,j))
    pairs=[];used=set()
    for diff,s1,s2,i,j in sorted(edges):
        if i in used or j in used:continue
        used.update([i,j]);pairs.append((i,j,s1,s2,hits[i][1],hits[j][1],diff))
    dump('prior_pairs.tsv',['seed_yes','seed_no','pos_yes','pos_no','gap'],[x[2:] for x in pairs])
    if not pairs:log('position comparison empty');return
    i,j,*other=zip(*pairs);a=t.tensor(i);d=t.tensor(j)
    log('Prior 。 vs none: position pairs',len(i),'exact',sum(x[-1]==0 for x in pairs),'max gap',max(x[-1] for x in pairs),'mean positions',*[f'{sum(z)/len(z):.4f}' for z in other[2:4]])
    for label,k in [('。',m.id['。']),('PERSON',-1)]:
        raw={key:b[key][:,k] for key in ('dp','dv','G','T','dilution','extra','grossExtra')};raw['dg']=aux['dg']
        diffs=boot({z:x[a]-x[d] for z,x in raw.items()})
        for z,x in raw.items():log('POSITION',label,z,'prior',f'{x[a].mean():+.4f}','none',f'{x[d].mean():+.4f}','gap',fmt(diffs[z]))

def matches(m,hits,b,aux):
    avail=[available(s) for _,_,s in hits];ledger=[]
    nosign_pairs(hits,m,b,aux,avail)
    log('=== Repeats: matched positive counts. Across: exact nearest lag; position within 12; no page reuse per panel. Within: nearest lag within 3. Gaps sign minus matched Han.')
    for sign in '。，？！':
        if sign not in m.id:log('absent from vocabulary',sign);continue
        for within in (False,True):
            pairs=match_controls(m,hits,avail,sign,within)
            for subset in (False,True):report_pairs(m,hits,b,avail,sign,'within' if within else 'across',pairs,ledger,subset)
    dump('matched.tsv',['method','sign','Han','seed_sign','seed_Han','count_sign','count_Han','lag_sign','lag_Han','pos_sign','pos_Han']+[k+'_'+side for k in MATCHKEYS for side in ('sign','Han')],ledger)

def sites(m,hits,b,aux):
    vals=[];nd=['seed','position','prior_dot','prefix_JSON'];h=list(aux)
    for j,label in ((m.id['。'],'dot'),(-1,'PERSON')):
        h.extend(label+'_'+k for k in b)
    for i,(seed,k,s) in enumerate(hits):
        avail=available(s)
        vals.append([seed,k,avail.get('。',(0,0))[0],json.dumps(s,ensure_ascii=False)]+[a[i].item() for a in aux.values()]+[float(x[i,j]) for j in (m.id['。'],-1) for x in b.values()])
    dump('sites.tsv',nd+h,vals)

def main(meta):
    global t
    pins(log,'START analysis');log('analyze.py sha256',sha('analyze.py'))
    assert meta['digest']==sha('poems.jsonl.gz') and meta['prepare']==sha('prepare.py') and meta['prereg']==sha('PREREG.md')
    m=model(log);import torch as t
    t.set_default_dtype(t.float64)
    with t.inference_mode():
        known_answers(); orig=m.embed.clone(); mods=edited(m)
        calibrate(m,evaluate(mods,control_sites(),'D109 archive anchor')[0]);hits=new_sites(m,meta)
        b,aux=evaluate(mods,hits,'D176 fresh first 疼')
        assert t.equal(m.embed,orig)
        sites(m,hits,b,aux);verdict=headline(m,hits,b,aux);matches(m,hits,b,aux)
        log('FINAL D176',verdict,'n',len(hits),'fresh. No earlier 疼 on any retained prefix.')
    pins(log,'END analysis'); log('ALL CHECKS PASS')

if __name__=='__main__':
    meta=json.loads(Path('ready.json').read_text(encoding='utf8')); assert meta['log']==sha('generation.txt')
    with open('output.txt','w',encoding='utf8',buffering=1) as fp:
        fp.write(Path('generation.txt').read_text(encoding='utf8'))
        def log(*a):
            print(*a,file=fp)
            if a and a[0] in ('D176','D109 calibration PASS; not in new estimates','FRESH','D176 PRIMARY','Matched T direction','FINAL D176','ALL CHECKS PASS'):print(*a,flush=True)
        try:main(meta)
        except Exception:
            log(traceback.format_exc());pins(log,'analysis failure');raise
