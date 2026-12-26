"""Rebuild D53 from text, probability tensors and raw descriptor weights. Independent audit, use dpy."""
import sys
sys.dont_write_bytecode=True
from base import *
from statistics import NormalDist
sys.stdout=open('audit.log','w',buffering=1)
print('AUDIT STOCK',digest(WEIGHT),'threads',T.get_num_threads(),'nice',os.nice(0)); print('G5 toy by direct rates',f'{(1/2)/(1/5):.4f} {(1/2)/(1/3):.4f} {(.7/1.3)/(.3/1.35):.6f}')
Nboot=1000
def boot(z,seed=SEED,draws=Nboot):
    # Multiplicities with same raw RNG stream as study. Batch sizes bounded.
    n=len(z); g=rng(seed); ans=[z.sum(0,keepdim=True)]
    b=min(draws, max(5,5_000_000//n))
    for off in range(0,draws,b):
        ids=T.randint(n,(min(b,draws-off),n),generator=g)
        mult=T.zeros(ids.shape,dtype=dbl).scatter_add_(1,ids,T.ones_like(ids,dtype=dbl)); ans.append(mult@z)
    return T.cat(ans)
def ci(x,upper=975):
    a=x[1:].sort().values
    return f'{float(x[0]):.2f} [{float(a[25]):.2f}, {float(a[upper]):.2f}]'
def ratio(a,b,c,d):return a*d/(b*c)
def qtile(vals,cut):
    return vals.sort().values[cut]
def groupR(v,w,ids):return ratio(v[ids].sum(-1),v[word].sum(),w[ids].sum(-1),w[word].sum())

def rowrank(v,w):
    table=[]
    for i in range(96):
        ids=(rows[i]&word).nonzero().flatten()
        if len(ids) and w[ids].sum()>0:table.append((groupR(v,w,ids).item(),i))
    lo,hi=min(table),max(table);print(f'all {len(table)} word rows highest row {hi[1]} {hi[0]:.2f}, lowest row {lo[1]} {lo[0]:.2f}; at least 1.5: {sum(r>=1.5 for r,_ in table)}')

def judge(name,ic,v,w,i,r):
    ids=T.tensor(groups[i]); actual=groupR(v,w,ids); assert abs(actual-r[0])<2e-7
    rs=groupR(v,w,shadow[i]); pct=(rs<actual).double().mean(); threshold=.95 if i==0 else .9875
    target=qtile(rs,int(threshold*10000)); lo=min((float(groupR(v,w,ids[ids!=a])),V[a]) for a in ids)
    low=qtile(r[1:],25); high=qtile(r[1:],975)
    a=actual>=1.5 and low>1; b=pct>threshold; c=lo[0]>=1.25
    call='PASS' if a and b and c else 'ruled out: size' if high<1.5 else 'ruled out: failed specificity/LOO' if a else 'undecided'
    print(f'{name} {names[i]} {ci(r)} (raw {actual:.6f}) random {pct:.1%} need {threshold:.2%} (critical >{target:.4f}), min leave-one-out {lo[0]:.4f} drop {lo[1]}; {call}')
    if ic:assert ci(r) in O[ic-1],(ic,ci(r),O[ic-1]);assert f'{pct:.1%}' in O[ic-1]
    return target,call

def signed(y):return y.reshape(-1).tolist()
O=(D/'output.txt').read_text().splitlines();ps,x,free,raw,h=sample(); n=len(x); t=T.arange(80); fi=free.nonzero().flatten(); cats=(~free).nonzero().flatten(); X=x[:,1:]; prev=x[:,:-1]; nf=len(fi)
idx=[a for a in range(len(ps)) if '貓' in ps[a]]; pos=[ps[a].index('貓')-1 for a in idx]; at=T.tensor(pos)
assert idx==cats.tolist()
assert (D/'cats.tsv').read_text().splitlines()[1:]==[f'{start+a}\t{p+1}\t'+ps[a].replace('\n','⏎').replace(' ','␣') for a,p in zip(idx,pos)]
print('corpus',n,'unique text',len(set(ps)),'seeds',start,'..',start+n-1,'prompt ~ temp 0.85 length',X.shape[1],'steps',X.numel(),'cats.tsv exact')
print('lowest seed',start+idx[0],ps[idx[0]][:14]);print('repeat cats',sum(ps[i].count('貓')>1 for i in idx),'of',len(idx),'total',sum(ps[i].count('貓') for i in idx))
step=h.sum(0); tot=step.sum(); se=((1-h)*h).sum().sqrt(); ESS=lambda a: a.sum()**2/a.sum(1).square().sum()
print(f'G4 first {len(idx)}, expected {tot:.1f} ({tot:.6f}) SE {se:.1f} z {(len(idx)-tot)/se:+.2f}; observed 1 in {n/len(idx):.0f}, expected 1 in {n/tot:.0f}; effective {ESS(h):.0f}, floor 40')
print('position deciles of length 10', [f'{v:.1%}' for v in step.reshape(-1,10).sum(1)/tot],T.bincount(at//10).tolist())
print('where-word after actual new',sum(c.index('貓')<80 and bool(where[I[c[c.index('貓')+1]]]) for c in ps if '貓' in c),'of',len(cats))
freq=T.bincount(X[free].flatten(),minlength=L); near=neighbour(freq);shadow=[shadows(g,near,i) for i,g in enumerate(groups)]
print('random sets: 10000 per group, unique in set, 20 neighbours by |log(freq ratio)|, source usage; neighbour ranges')
for ids in groups:
    print('; '.join(f'{V[a]} {freq[a]} vs {freq[near[a]].min()}..{freq[near[a]].max()}' for a in ids))
# Direct count tables per position for written cases, and historical x-check.
tabs=T.stack([T.tensor([c in cs for c in V]) for cs in chars+["白髮老霜"]]+[word])

def dice(y,label):
    clean=(y!=cat).all(1); case=y[~clean]; position=(case==cat).int().argmax(1); ix=T.arange(len(case)); no=T.bincount((y[clean]+t*L).flatten(),minlength=L*80).reshape(80,L).double()/clean.sum()
    print(label,len(case),'first cats of',len(y),'next row76',int(((position<79)&where[case[ix,(position+1).clamp_max(79)]]).sum()))
    for side,mask in [('before',t<position[:,None]),('after',t>position[:,None])]:
        M=[]
        for values in list(tabs[:5])+[word]:
            M.extend([(values[case]&mask).sum(1).double(),mask.double()@no[:,values].sum(1)])
        b=boot(T.stack(M,1)); W0,W1=b[:,-2:].T; coverage=[]
        for i,g in enumerate(names):
            found,control=b[:,i*2:i*2+2].T; expect=control*W0/W1; r=found/expect
            fmt=ci(r) if found[0]>0 else f'0.00 [0.00, {3.689/expect[0]:.2f}] (Poisson rescue)'
            print(f'{label} {side} {g} {found[0]:.0f} / {expect[0]:.1f} in {int((M[i*2]>0).sum())} poems {fmt}')
            if label=='actual' and side=='before':
                upper=float(qtile(r[1:],975)) if found[0] else 3.689/expect[0].item(); lower=float(qtile(r[1:],25)); coverage.append((lower,upper))
        if label=='actual' and side=='before':dice.cov=coverage

dice(X,'actual');old=[]
for path in ['wave2-D08/corpus-fresh','wave4-D26/corpus','wave5-D40/corpus','wave5-D41/corpus','wave5-D42/poems-on','wave5-D42/poems-fresh-on','wave6-D47/poems-fresh-on']:
    tmp=data(Path('../20261224-'+path+'.jsonl.gz'));print(path,len(tmp),sum('貓' in p for p in tmp));old+=tmp
print('historical text overlap new',len(set(ps)&set(old)),'historical unique',len(set(old)));dice(encode(old)[:,1:],'historical');del old,ps
stamp('spontaneous counts done')
# Precompute exact controlling cells by (place,prev). Cat cases can have all cat-free partners, free sources cannot partner themselves.
C=80*L; label=prev+t*L
def by(xcol,v,size=C):return T.bincount(xcol.flatten(),weights=v.flatten(),minlength=size)
F=free[:,None].expand_as(h).double(); nn=by(label,F); den=nn[label]-F; hm=h*(den>0)
print(f'partner mass {hm.sum()/tot:.9%}, dropped steps {int(((h>0)&(den<1)).sum())}, effective {ESS(hm):.0f}, matched written: {int((den[cats,at]>0).sum())}/{len(cats)}')
# strict control and position mix. Counts start at zero after each mark.
mark=T.tensor([c in marks for c in V]); pm=mark[prev]
dm=t-(pm*t).cummax(1).values; dw=t-((prev==0)*t).cummax(1).values
strict=(t*6+dm.clamp_max(5))*4+(dw>=5).long()+(dw>=10).long()+(dw>=20).long(); ns=by(strict,F,1920)
print('strict uncovered hazard mass',float(h[ns[strict]==0].sum()));del dm,dw
print('actual after 的',int((prev[cats,at]==I['的']).sum()),'actual clause opens',int(pm[cats,at].sum()))
for lab,mask in [('的',prev==I['的']),('clause',pm)]:
    w=raw[free];u=mask[free];d=w.sum(0);d/=d.sum(); print(f'{lab} X1 {w[u].sum()/w.sum():.1%} controls {u.double().mean(0)@d:.1%}, conditional P ratio {w[u].mean()/w[~u].mean():.2f}; full at-risk {(mask*h).sum()/tot:.1%}, matched {u.double().mean(0)@step/tot:.1%}')
    del w,u
# Uncentered moment algebra with group partial sums to get X1 partial R2; use consistent cell counts.
Y=raw.log()*F; sh=by(label,Y); n0=nn.view(80,L); sh0=sh.view(80,L)
def var(y,s,count):return y.square().sum()-(s.square()/count.clamp_min(1)).sum()
TSS=var(Y,Y.sum(),F.sum());print('X1 variance of log p; position, last char, joint:',*[f'{1-var(Y,sv,ct)/TSS:.1%}' for sv,ct in [(sh0.sum(1),n0.sum(1)),(sh0.sum(0),n0.sum(0)),(sh,nn)]])
isde=(prev==I['的']); sd=Y[isde].sum();nd=F[isde].sum();print(f'的 binary alone {1-(Y.square().sum()-sd**2/nd-(Y.sum()-sd)**2/(F.sum()-nd))/TSS:.1%}')
# Jacobian check by exact refitted delete-block estimates; retain n, h_free, h_cases, sum features, h*features, by cell in 29 blocks.
bsize=10000; B=n//bsize; assert B*bsize==n
block=(T.arange(n)//bsize)[:,None]*C+label
bc=lambda v:by(block,v,B*C).reshape(B,80,L)
base=T.stack([bc(F),bc(h*F),bc(h*(1-F))]); ff=F[:,0]; HF=h*F; HH=h-HF
sufficient=[]; led=[]; ids={}; ag=[]; xx=[]; pl=[]
def entry(i,key,a,b):
    ids[i,key]=len(led);led.extend([a,b])
def matched(hits):
    means=by(label,hits*F);return (means[label]-hits*F)/den.clamp_min(1)
def before(mask):return T.nn.functional.pad(mask[:,:-1].cumsum(1,dtype=T.int16),(1,0))
# group 5 is card, 6 words, 7 either-order white-hair pairs
for i in (0,1,2,3,4,6,5,7):
    if i==7:
        b=x==I['白']; hair=T.tensor([c in '髮頭絲' for c in V])[x]
        occ=(b[:,1:]&hair[:,:-1])|(hair[:,1:]&b[:,:-1])
    else:occ=tabs[i,X]
    pref=before(occ); a=pref.double(); partner=matched(a); avg=a[free].mean(0)
    entry(i,'place',(h*a).sum(1),h@avg);entry(i,'both',(hm*a).sum(1),(hm*partner).sum(1))
    if i in [0,6]:
        mu=by(strict,F*a,1920)/ns.clamp_min(1);entry(i,'strict',(h*a).sum(1),(h*mu[strict]).sum(1))
        ag.append((pref,avg))
    if i==0:
        has=(a>0).double();print(f'aging any place {(h*has).sum()/tot:.1%} vs {has[free].mean(0)@step/tot:.1%}; same-last {(hm*has).sum()/hm.sum():.1%} vs {(hm*matched(has)).sum()/hm.sum():.1%}')
        last=tabs[0,prev].double();print(f'aging directly before {(h*last).sum()/tot:.2%} vs {last[free].mean(0)@step/tot:.2%}');del last,has
    if i<5 or i==6:
        sufficient.append(T.stack([bc(F*a),bc(HF*a),bc(HH*a)]));pl.append(pref[free].byte())
        short=a-T.nn.functional.pad(a[:,:-10],(10,0));entry(i,'near',(hm*short).sum(1),(hm*matched(short)).sum(1))
        if i<5:xx.append(pref.byte())
    del partner,avg,a,pref
    stamp(f'feature {i}')
del block,strict,pm,ns,F,HF,HH,den,occ,ff
# regress de-meaned counts via moments
cross=T.zeros((5,5),dtype=dbl); xy=T.zeros(5,dtype=dbl); sumZ=T.zeros((C,5),dtype=dbl)
for q in fi.split(10000):
    Z=T.stack([a[q].flatten() for a in xx],1).double(); yy=Y[q].flatten();cross+=Z.T@Z;xy+=Z.T@yy; sumZ.index_add_(0,label[q].flatten(),Z)
cross-=sumZ.T@(sumZ/nn.clamp_min(1)[:,None]);xy-=sumZ.T@(sh/nn.clamp_min(1))
print(f'X1 age increment {xy[0]**2/cross[0,0]/TSS:.2%}, five jointly {xy@T.linalg.solve(cross,xy)/TSS:.2%}')
del Y,Z,xx
# Matched control weights computed by separating case and free donor totals, not double-counting the source.
baseN,freeH,caseH=base.sum(1).reshape(3,-1)
u=freeH/(baseN-1).clamp_min(1)+caseH/baseN.clamp_min(1)
ctrl=(u[label]-hm/(baseN[label]-1).clamp_min(1))*free[:,None]
# ignore singleton self-weight; those free rows have no eligible mates
ctrl-=((baseN[label]==1)*free[:,None]*h)
assert abs(ctrl.sum()-hm.sum())<1e-8

def totals(z,short=False):
    w=z.flip(1).cumsum(1).flip(1);w=T.nn.functional.pad(w[:,1:],(0,1))
    if short:w[:,:-10]-=w[:,10:].clone()
    return by(X,w,L)
place0=(steph:=step.flip(0).cumsum(0).flip(0))-step
hist=T.bincount((X[free]+L*t).flatten(),minlength=C).reshape(80,L).double()/nf
weights={'place':(totals(h),place0@hist),'both':(totals(hm),totals(ctrl)),'near':(totals(hm,True),totals(ctrl,True))}
print('same last single characters',', '.join(f'{c} {groupR(*weights["both"],[I[c]]):.2f}' for c in chars[1]));rowrank(*weights['both'])
# Resampling exact study before, conditional on fixed matches
z=boot(T.stack(led,1));del led

def read(i,key):
    v=ids[i,key];w=ids[6,key];return ratio(z[:,v],z[:,w],z[:,v+1],z[:,w+1])
main_results={}; fits=0
for key,k in [('place',38),('both',100),('near',0)]:
    print('BEFORE',key,'fixed comparators')
    for i,gname in enumerate(names):
        r=read(i,key); _,call=judge(key,k+i if k else 0,*weights[key],i,r);main_results[key,i]=call
        if key=='place':fits+=int(dice.cov[i][0]<=r[0]<=dice.cov[i][1])
print('dice cover',fits,'of 5 required 4');assert fits>=4
print('strict clause and stanza aging',ci(read(0,'strict')),'card',ci(read(5,'both')),'pairs',ci(read(7,'both')))
# Exact deleted chunks with means and eligibility recomputed, not held fixed. Jackknife SE of log ratio; compare paired bootstrap.
FITS=T.stack(sufficient); del sufficient

def leave(a):return T.cat([a.sum(1,keepdim=True),a.sum(1,keepdim=True)-a],1)
for kind in ['place','both']:
    N,U,VV=leave(base if kind=='both' else base.sum(-1,keepdim=True)); vals=[]
    for suff in FITS:
        Y,UY,VY=leave(suff if kind=='both' else suff.sum(-1,keepdim=True))
        if kind=='both':
            aa=UY*(N>1)+VY*(N>0);cc=((U*Y-UY)/(N-1).clamp_min(1))*(N>1)+(VV*Y)/N.clamp_min(1)
        else:aa=UY+VY;cc=((U+VV)*Y)/N
        vals.append((aa.sum((1,2)),cc.sum((1,2))))
    for i in range(5):
        a,b=vals[i];c,d=vals[5];r=ratio(a,c,b,d);assert abs(read(i,kind)[0]-r[0])<1e-7
        sd=r[1:].log().std()*((B-1)/B**.5); z95=NormalDist().inv_cdf(.975)
        print(f'refit {B} x {bsize} {kind} {names[i]} {r[0]:.5f} log-SE {sd:.5f} vs frozen {read(i,kind)[1:].log().std():.5f}; 95% [{r[0]*math.exp(-sd*z95):.3f}, {r[0]*math.exp(sd*z95):.3f}]')
del FITS,ctrl,hm,label,base
# S4 exact luck
rg=rng(SEED+9)
for ncase in [15,40]:
    tp=T.multinomial(step,ncase*10000,True,generator=rg).view(10000,ncase);b=fi[T.randint(nf,tp.shape,generator=rg)]; A,C0=[(a[b,tp].double().sum(1),avg[tp].sum(1)) for a,avg in ag];r=ratio(A[0],C0[0],A[1],C0[1]);print(f'luck {ncase} of 10000 null samples hit 1.5: {(r>=1.5).double().mean():.1%}')
stamp('BEFORE primary complete')
# AFTER: reconstruct each arm independently from JSON text
triples=data(D/'twins.jsonl.gz'); A=T.stack([encode([r[j] for r in triples]) for j in (3,4,5)]); j=T.tensor([r[2] for r in triples]);d=t+1-j[:,None];assert len(j)==len({r[1] for r in triples})
print('AFTER',len(j),'distinct source poems, mean remaining',f'{(80-j).double().mean():.1f}')
print('S2 next row76 counts',where[A[:,T.arange(len(j)),j]].sum(1).tolist())
for key,mask in [('full',d>0),('10',(d>0)&(d<=10))]:
    a,b,c=[T.bincount(y[mask],minlength=L).double() for y in A]
    print('AFTER',key,'word denominators',*[int(v[word].sum()) for v in [a,b,c]])
    if key=='full':rowrank(a,b)
    # concatenate source-level counts by character, paired across all arms for bootstrap
    page=T.zeros((3,len(j),L),dtype=dbl)
    for ix,y in enumerate(A):page[ix].scatter_add_(1,y,mask.double())
    uids=sum(groups,[]); pp=page[:,:,uids]; ww=page[:,:,word].sum(-1); vect=T.cat([pp,ww[:,:,None]],2)
    rawB=boot(vect.transpose(0,1).reshape(len(j),-1)); byarm=rawB.reshape(Nboot+1,3,-1)
    def get(which,other=1):
        xx,yy=byarm[:,0],byarm[:,other];pos=[uids.index(x) for x in which];return ratio(xx[:,pos].sum(1),xx[:,-1],yy[:,pos].sum(1),yy[:,-1])
    thresholds=[]
    for i,grp in enumerate(groups):
        r=get(grp);cut,call=judge('after '+key,141+i if key=='full' else 0,a,b,i,r);thresholds.append(cut)
        print(' counts CAT OWN RARE',*[int(s[grp].sum()) for s in (a,b,c)],'CAT/RARE',ci(get(grp,2)))
        if key=='full':main_results['after',i]=call
        if i==0:print(' same draws upper order 975 (not 976) gives',ci(r,974))
    print('snow',key,*[int(v[I['雪']]) for v in [a,b,c]],'CAT / OWN',ci(get([I['雪']]),974),'CAT / RARE',ci(get([I['雪']],2),974))
    T.save((vect[:2].clone(),T.stack(thresholds)),f'pair-{key}.pt')
for test in ['place','both']:
    v=[main_results[k,i] for k in [test,'after'] for i in range(5)];print(test,'and after',v.count('ruled out: size'),'of',len(v),'ruled out by upper bound alone'); assert all(c=='ruled out: size' for c in v)
    print('REGISTERED',test,'NO STRUCTURE')
stamp('AFTER complete')
# Keep serial computations within the same dpy slot. Run fast diagnostics prior to costly extra placebo replays.
import runpy,traceback
for follow in ['power.py','swaps.py','collect.py']:
    log0=sys.stdout
    try:runpy.run_path(follow)
    except Exception:traceback.print_exc(file=log0)
    finally:sys.stdout=log0
    stamp('end stage '+follow)
# Reproduce both permutation gates independently, holding cell totals explicit. pl order: five groups, words.
pro=T.stack(pl,2);del pl; hf=h[free]; ref=hf.sum(0)@pro.double().mean(0);rng0=rng();out=[]
for rep in range(20):
    donor=hf[T.randperm(nf,generator=rng0)]; hit=T.stack([(donor*pro[:,:,i]).sum() for i in range(6)]);out.append(ratio(hit[:5],hit[5],ref[:5],ref[5]))
res=T.stack(out);print('G6 20 deals',*[f'{q:.3f}' for q in res.mean(0)],'first',*[f'{q:.3f}' for q in res[0]],'max scatter',f'{res.std(0).max():.3f}');assert (res.mean(0)-1).abs().max()<.05
# Same-last gate. For fixed item total in each cell: sum(raw weight x other-item mean) recoverable from cell aggregates and weighted observation.
rng0=rng(SEED+2);out=T.zeros((10,2,6),dtype=dbl)
# match study generator order by drawing permutations sequentially; equivalent grouping via stable sort of categorical keys
lp=prev[free].T.contiguous(); hp=hf.T.contiguous(); pro=pro.transpose(0,1).contiguous();
for rep in range(10):
    for pos in range(80):
        def perm():
            ii=T.randperm(nf,generator=rng0);return ii[lp[pos,ii].argsort(stable=True)]
        a0,b0=perm(),perm();sw=T.empty(nf,dtype=dbl);sw[b0]=hp[pos,a0];ct=n0[pos][lp[pos]];sw[ct<=1]=0
        pp=pro[pos].double(); out[rep,0]+=sw@pp
        W0=sw/(ct-1).clamp_min(1); comp=by(lp[pos],W0,L)[lp[pos]]-W0;out[rep,1]+=comp@pp
    if rep in (0,4):stamp('matched gate iteration '+str(rep+1))
res=ratio(out[:,0,:5],out[:,0,5:],out[:,1,:5],out[:,1,5:]);print('matched G6 10 deals',*[f'{q:.3f}' for q in res.mean(0)],'max scatter',f'{res.std(0).max():.3f}');assert (res.mean(0)-1).abs().max()<.05
print('AUDIT COMPLETE',digest(WEIGHT));assert digest(WEIGHT)==stocksha
