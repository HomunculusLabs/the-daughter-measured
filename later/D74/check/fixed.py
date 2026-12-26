import sys
sys.dont_write_bytecode=True
from basis import *
from collections import defaultdict
from contextlib import redirect_stdout

# Calculate unnormalized merged weights via exponentiation and indexed addition.
# KL uses base-2 logs; draw is taken only after converting merged laws to logits.
def kl(a,b): return (a*(a/b).log2()).sum(-1)
def full(seq,state):
    logits=project(state); ptr=m._scores(state,'pointer',2)
    return mix(logits,ptr,seq),logits,ptr

def calibration(seq):
    writes=[]; keys=[]
    for chunk in seq.split(32):
        r=norm(bottom(chunk)[0]); alpha=m._scores(r,H10,0).softmax(-1)
        writes.append(alpha@ov(r,H10)); keys.append(mat(r,H10,'k')[...,:half])
    z=t.cat(writes); k=t.cat(keys)
    overall=z.mean((0,1)); cnt=t.bincount(seq.flatten(),minlength=V)
    by=t.stack([z[seq==i].mean(0) if c else overall for i,c in enumerate(cnt)])
    return overall,by,cnt,k[seq==D].mean(0),k[~t.isin(seq,markids)].mean(0)

def features(ss):
    # Independent scan over strings to determine all eligible period contacts.
    targets=[]; ending=[]; band=[]
    for r,s in enumerate(ss):
        j=1
        for i,c in enumerate(s[:T]):
            if c=='。':
                if i>=20: band.append((r,i,j))
                if 3<=i-j<=5: targets.append((r,i,j))
                if i-j>=2: ending.append((r,i,int(s[i-2:i]=='愛你')))
            if c in marks: j=i+1
    return [t.tensor(z).T for z in [targets,ending,band]]

# Local re-read: previous copy keys, including earlier half of self key, are fixed.
def intervention(seq,middle,h,alpha,value,sibling,final,p,sites,ends,bank):
    b,time,j=sites; n=t.arange(len(b)); ix=t.arange(T)
    q=mat(h[b,time],H10,'q'); k=mat(h,H10,'k')[b]
    def scores(l,r):
        return (l[:,None]@r.transpose(-1,-2)).squeeze(1)/math.sqrt(w)
    shift=scores(q[:,:half],F.pad(k[:,:-1,:half],(0,0,1,0)))
    own=scores(q[:,half:],k[:,:,half:]); pos=W['position.0'][time,:T].masked_fill(ix>time[:,None],-t.inf)
    a=alpha[b,time]; orig=p[b,time]
    base=middle[b,time]+sibling[b,time]
    oldkeys=mat(final,'pointer','k')
    pre=F.pad(oldkeys[:,:-1,:half],(0,0,1,0))[b]; now=oldkeys[b,:,half:]
    v=value[b]
    def predict(address):
        y=base+(address[:,None]@v).squeeze(1)
        x=norm(block(y,1)); now[n,time]=mat(x,'pointer','k')[:,half:]
        logits=project(x); query=mat(x,'pointer','q')
        z=scores(query[:,:half],pre)+scores(query[:,half:],now)+W['position.2'][time,:T]
        z[ix>time[:,None]]=-t.inf
        return draw(mix(logits,z,seq[b]).log())
    raw=pos+shift+own
    assert t.allclose(raw.softmax(1),a,atol=1e-12,rtol=0.)
    assert t.allclose(predict(a),orig,atol=1e-12,rtol=0.)
    def without(at):
        val=raw.clone(); val[n,at]=-t.inf
        return predict(val.softmax(1))-orig
    first=without(j); second=without(j+1)
    swapped=shift.clone(); swapped[n,j]=shift[n,j+1]; swapped[n,j+1]=shift[n,j]
    route=t.stack((a[n,j],pos.softmax(1)[n,j],(pos+own).softmax(1)[n,j],(pos+shift).softmax(1)[n,j],(pos+own+swapped).softmax(1)[n,j],first.abs().sum(1)/2,second.abs().sum(1)/2,first[:,0]),1)
    # Independent post hoc check: rebuild the score from source halves, no
    # closed-form updates. Endings can end longer runs, not just two-word ones.
    b,time,lv=ends; j=time-2; n=t.arange(len(j)); z=mat(h[b,time],H10,'q')
    old=mat(h,H10,'k')[b]; early=F.pad(old[:,:-1,:half],(0,0,1,0))
    other=scores(z[:,half:],old[:,:,half:])+W['position.0'][time,:T]
    other[ix>time[:,None]]=-t.inf
    arr=[]
    for key in bank:
        early[n,j]=key
        att=(other+scores(z[:,:half],early)).softmax(1)
        yy=middle[b,time]+sibling[b,time]+(att[:,None]@value[b]).squeeze(1)
        prob=draw(project(norm(block(yy,1))))[:,0]
        arr.extend([att[n,j],prob])
    return route,t.stack([lv,*arr],1)

def verify():
    ref=texts('stock'); tokens=ids(ref)[:,:T]; aux=ids(texts('calibration'))[:,:T]
    mu,word,ncal,dot,lex=calibration(aux)
    print('calibration',len(aux),'missing current token, grand mean fallback sites',int((ncal[tokens]==0).sum()),clock())
    at=t.arange(T); delta=at[:,None]-at[None,:]
    labels='zero vok pok grand query pointerOff direct mlp other both lag1Cut lag6+Cut lag1 tv flip'.split()
    blocks=[]; diff0=[]; mass=t.zeros(3,V); cut_at=[]; curves=[]; explore=[]
    measured=t.zeros(2); err=0.
    for offset in range(0,N,24):
        seq=tokens[offset:offset+24]; rows=ref[offset:offset+24]
        mid,_=bottom(seq); h=norm(mid); scores=m._scores(h,H10,0)
        alpha=scores.softmax(2); v=ov(h,H10); a=alpha@v
        b=m._scores(h,H11,1).softmax(-1)@ov(h,H11)
        s=mid+b; f0=ff(s+a,1); f1=ff(s,1)
        last=norm(s+a+f0); zero=norm(s+f1)
        P,l,k=full(seq,last); Q,ll,kk=full(seq,zero)
        if not offset:
            ref0=load(threads=1); ref0.W[H10+'.o'].zero_()
            err=max((P.log()-m.forward(seq)).abs().max().item(),(Q.log()-ref0.forward(seq)).abs().max().item()); assert err<1e-8
            print('max error independent intact & zero vs released forward',err)
        p,q=draw(P.log()),draw(Q.log()); d=q-p
        mass+=t.stack([z.sum((0,1)) for z in (p,d,d.abs())]); diff0.append(d[:,:,[Z,D]])
        route,ends,band=features(rows)
        rp,xp=intervention(seq,mid,h,alpha,v,b,last,p,route,ends,(lex,dot))
        curves.append(rp); cut_at.append(route[0]+offset); explore.append(xp)
        r,i,j=band; hit=(i-j>=3)&(i-j<=5)
        measured[0]+=alpha[r[hit],i[hit],j[hit]].sum()
        measured[1]+=sum(alpha[r,i,i-lag].sum() for lag in [3,4,5])
        def loss(z): return kl(P,full(seq,norm(z))[0])
        def replace(u): return loss(block(s+u,1))
        def remove(mask): return replace(scores.masked_fill(mask,-t.inf).softmax(-1)@v)
        results=[kl(P,Q),kl(P,mix(ll,k,seq)),kl(P,mix(l,kk,seq)),replace(mu),replace(word[seq]),kl(l.softmax(-1),ll.softmax(-1)),loss(s+f0),loss(s+a+f1),loss(block(mid+a,1)),loss(block(mid,1)),remove(delta==1),remove(delta>=6),(alpha*(delta==1)).sum(2),d.abs().sum(2)/2,(p.argmax(2)!=q.argmax(2)).double()]
        blocks.append(t.stack(results,dim=2))
        if offset%240==0: print('re-read',offset+len(rows),'stock poems',clock())
    allvals=t.cat(blocks); summary=avg(allvals.mean(1)).T
    print('steps',tokens.numel(),'band at 。, t>=20, 3–5 back mass on current first',f'{measured[0]/measured[1]:.5f}')
    for tag,vv in zip(labels,summary): print(tag,ci(vv))
    ratio=summary[4]/summary[0]; voc=(summary[0]+summary[1]-summary[2])/(2*summary[0]); print('query/zero',ci(ratio),'vocabulary share',ci(voc))
    print('H1 lower bounds >0.40 and >0.50:',inter(ratio)[0]>.4 and inter(voc)[0]>.5)
    who=t.cat(cut_at); curves=t.cat(curves); estimate=avg(curves,who).T
    print('H2 isolated at period: 3–5 characters since a mark,',len(who),'sites,',len(who.unique()),'poems')
    for tag,vv in zip(['normal','position','noPredecessor','noOwn','swapPredecessor','cutFirstTV','cutSecondTV','cutFirstDelta~'],estimate): print(tag,ci(vv))
    a,b,c=estimate[0]-estimate[1],estimate[0]-estimate[2],estimate[5]-estimate[6]
    print('H2 first-pos',ci(a),'first-noPrev',ci(b),'first-second TV',ci(c))
    print('H2 >=0.10 and >=0.05, TV first larger, positive lower bounds:',bool(a[0]>=.10 and b[0]>=.05 and c[0]>0 and all(inter(vv)[0]>0 for vv in (a,b,c))))
    print('exploratory, pointer absent, at t−2 swap shifted key alone, full score recomputation')
    xp=t.cat(explore)
    for label,mask in [('愛你。',xp[:,0]==1),('other endings',xp[:,0]==0)]:
        v=xp[mask,1:].mean(0); print(label,int(mask.sum()),'non-mark and 。 attention,P(~), ΔP(~)',*[f'{q:.5f}' for q in [*v,v[3]-v[1]]])
    d0=t.cat(diff0); lv=t.zeros_like(tokens,dtype=t.bool)
    lv[:,2:]=(tokens[:,:-2]==A)&(tokens[:,1:-1]==Y)&(tokens[:,2:]==D)
    for name,mask in [('。',tokens==D),('愛你。',lv),('other。',(tokens==D)&~lv)]:
        r,i=t.where(mask); print('global cut Δ~',name,len(r),ci(avg(d0[r,i,0],r)))
    print('largest mean absolute output mover',m.vocab[int(mass[2].argmax())],f'{mass[2].max()/tokens.numel():.6f}','sign share ~。，？！⏎␣',f'{mass[2,markids].sum()/mass[2].sum():.5f}')
    # Signed and unsigned output deltas, counts and per-query KL/TV rechecked
    # against independent forward rather than interpolated from printed values.
    atab=table('atlas'); wr=table('writes'); assert len(atab)==len(wr)==V
    n=t.bincount(tokens.flatten(),minlength=V); stock,cut=[t.bincount(ids(texts(tag))[:,1:].flatten(),minlength=V)/N for tag in ('stock','cut')]
    totals=t.zeros(V,allvals.shape[-1]); totals.index_add_(0,tokens.flatten(),allvals.flatten(0,1))
    werr=0.
    for i,(ar,wrrow) in enumerate(zip(atab,wr)):
        assert m.vocab[i].replace(' ','␣').replace('\n','⏎')==ar['query']==wrrow['next']
        assert int(ar['id'])==int(wrrow['id'])==i and int(ar['n'])==n[i] and int(ar['n_calibration'])==ncal[i]
        wt=t.tensor([float(wrrow[c]) for c in ('mean_p_stock','d_mean_p','mean_abs_dp','free_stock','free_cut')])
        werr=max(werr,(wt-t.cat([mass[:,i]/tokens.numel(),t.stack([stock[i],cut[i]])])).abs().max().item())
        if not n[i]: continue
        tab=t.tensor([float(ar[c]) for c in ['zero','vocabOnly','pointerOnly','grandMean','queryMean','pointerOff','directOnly','mlpOnly','L1H1zero','bothZero','cutLag1','cutLag6+','lag1','tvZero','flip']]); werr=max(werr,(tab-totals[i]/n[i]).abs().max().item())
    print('atlas.tsv and writes.tsv',V,'IDs',int((n>0).sum()),'observed queries. deviations on tested scalar columns',werr); assert werr<1e-7
    # Select high-TV frequent pairs in first half and compute held-out changes.
    pairs=tokens[:,:-1]*V+tokens[:,1:]
    halves=[]
    for part in (slice(None,N//2),slice(N//2,None)):
        g=pairs[part].flatten(); freq=t.bincount(g,minlength=V*V); tv=t.bincount(g,weights=allvals[part,1:,-2].flatten(),minlength=V*V)/freq.clamp_min(1)
        pd=t.bincount(g,weights=d0[part,1:,1].flatten(),minlength=V*V)/freq.clamp_min(1); halves.append((freq,tv,pd))
    n0,t0,_=halves[0]; n1,t1,d1=halves[1]
    for j in t0.masked_fill(n0<300,-1).argsort(descending=True)[:4].tolist():
        print('first-half n>=300',m.decode([j//V,j%V]),int(n0[j]),f'{t0[j]:.5f}','held-out n TV d。',int(n1[j]),f'{t1[j]:.5f}',f'{d1[j]:.5f}')

with open('fixed.log','w',buffering=1) as f,redirect_stdout(f):
    report_start(); verify(); report_end(); print('FIXED COMPLETE')
print('FIXED COMPLETE',clock())
