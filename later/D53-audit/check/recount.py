"""D53-audit-v. No D53 modules imported. Run from this directory with assigned dpy."""
import sys, gzip, json, hashlib, math, time, os
from pathlib import Path
sys.dont_write_bytecode=True
import torch as t
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, WDIR
D=Path('../20261225-wave7-D53'); A=Path('../20261225-burn-D53-audit')
seed=20261225; first=53000001
weight=Path(WDIR)/'model.safetensors'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
def stamp(s):print(s,'%.1fs'%(time.monotonic()-start),flush=True)
assert sha(weight)==expected
t.set_num_threads(1);t.set_grad_enabled(False)
m=load(threads=1);v=m.vocab; idx=m.id; cat=idx['貓']; V=len(v); d=t.float64
classes=['aging','kinship','time','winter','wine']; chars=['白髮老霜絲頭','姊妹姐娘女親家','年歲昔今','冬雪寒','酒滴醉']; members=[m.encode(s) for s in chars]
marks='~。，？！\n ';wd=t.tensor([z not in marks+'＊貓' for z in v]); desc=m.W['descriptors'][:96]>.4; wh=desc[76]
lookup=t.stack([t.tensor([z in s for z in v]) for s in chars]+[wd]).T.double()
lastchar=idx['的']; C=80
rng=lambda s=seed:t.Generator().manual_seed(s)
readpt=lambda name:t.load(D/name,weights_only=True,map_location='cpu')
def fromgz(f):
    with gzip.open(f,'rt') as stream:return [json.loads(line) for line in stream]
def encoded(text):
    return t.tensor([m.encode(s) for s in text])

def summarize(raw):
    pn=raw.sum(1); pr=raw.sum(0); ex=pr.sum(); se=(ex-raw.square().sum()).sqrt()
    return float(ex),float(se),float(ex**2/pn.square().sum())

def indices(f):return f.nonzero(as_tuple=True)[0]

def data():
    poems=fromgz(D/'poems.jsonl.gz'); ids=encoded(poems); assert ids.size()==(290000,81) and ids[:,0].eq(0).all() and not ids.eq(1).any()
    occ=(ids==cat);free=~occ.any(1); prob=readpt('odds.pt').double();assert prob.size()==(290000,80) and prob.min()>0 and prob.max()<1
    risk=prob.clone(); at=occ.long().argmax(1);case=indices(~free);risk[case]*=t.arange(C)<at[case,None]
    return poems,ids,free,prob,risk,case,at

def resample(rows,count=1000,gen=None):
    # row 0 = full statistic; each replicate selects n sources jointly across columns
    if gen is None:gen=rng()
    n=len(rows);out=[rows.sum(0,keepdim=True)]
    for i in range(0,count,25):
        b=min(count-i,25); draw=t.randint(n,(b,n),generator=gen)+t.arange(b)[:,None]*n
        matrix=t.bincount(draw.ravel(),minlength=n*b).reshape(b,n).to(d)
        out.append(matrix@rows)
    return t.cat(out)

def rr(rows):
    observed,expected=rows.unbind(1);return (observed[:,:-1]/observed[:,[-1]])/(expected[:,:-1]/expected[:,[-1]])

def ci(x,hi=975):
    q=t.sort(x[1:]).values;return f'{x[0]:.2f} [{q[25]:.2f}, {q[hi]:.2f}]'

def refs(freq,members,offset):
    # independent character-by-character ranking, exclude all predeclared groups and reject duplicate members
    pool=[i for i,z in enumerate(v) if z not in ''.join(chars) and wd[i] and freq[i]]
    vals=freq.tolist();g=rng(seed+offset);mat=[]
    for i in members:
        order=sorted(pool,key=lambda j:abs(math.log(vals[i])-math.log(vals[j])))[:20]
        mat.append(t.tensor(order)[t.randint(20,(40000,),generator=g)])
    q=t.stack(mat,1);keep=(q.sort(1).values.diff(dim=1)>0).all(1);result=q[keep][:10000]; assert len(result)==10000
    return result

def distribution(a,b,shadow):
    def lift(ids):return (a[ids].sum(-1)/a[wd].sum())/(b[ids].sum(-1)/b[wd].sum())
    thresholds=[]
    for i,ids in enumerate(members):
        z=lift(shadow[i]);p=lift(ids);cut=z.kthvalue([9501,9876][i!=0]).values;thresholds.append(cut)
        loo=min((float(lift([o for o in ids if o!=j])),v[j]) for j in ids)
        print(classes[i],f'RR {p:.6f} rank {float((z<p).double().mean()):.1%} cutoff >{cut:.4f}, min LOO {loo[0]:.4f} w/o {loo[1]}')
    rows=[(float(lift(indices(dsc&wd))),i) for i,dsc in enumerate(desc) if (dsc&wd).any() and b[dsc&wd].sum()>0]
    print('row count',len(rows),'min',min(rows),'max',max(rows))
    return t.stack(thresholds)

def prefixes(ids,free,prob,h,at,case,shadows):
    # one chronological scan. Accumulate sufficient statistics on the prefix prior to observing each new character.
    n=len(ids); fi=indices(free); N=len(fi);F=free.to(d); block=t.arange(n)//10000;NB=int(block.max())+1
    z=t.zeros((n,10),dtype=d) # groups(5), words, card, white-hair pairs, has-aging, immediate
    place=t.zeros((n,2,6),dtype=d);both=t.zeros((n,2,8),dtype=d);strict=t.zeros((n,2,2),dtype=d)
    lastm=t.zeros(n,dtype=t.long);lastwave=lastm.clone(); extra=t.zeros((2,2),dtype=d)
    dropped=0;miss=0.;frac=t.zeros_like(h);jkt=t.zeros((NB+1,2,2),dtype=d)
    ln_total=t.zeros((6,6),dtype=d); pooled=t.zeros((V,2),dtype=d); raw2=0.;sqfull=0.;agehist=t.empty((N,C),dtype=t.uint8);wordhist=t.empty_like(agehist)
    age4=t.tensor([c in '白髮老霜' for c in v]);hair=t.tensor([c in '髮絲頭' for c in v]);bai=idx['白'];den=t.zeros_like(h)
    for j in range(C):
        p=ids[:,j]; nxt=ids[:,j+1];w=h[:,j];fp=p[fi]; e=z[fi].mean(0)
        place[:,0]+=w[:,None]*z[:,:6];place[:,1]+=w[:,None]*e[:6]
        extra[0]+=w@z[:,8:];extra[1]+=w.sum()*e[8:]
        count=t.bincount(fp,minlength=V);sums=t.zeros((V,z.size(1)),dtype=d).index_add_(0,fp,z[fi]);denom=count[p]-F
        ok=denom>0;skip=(~ok)&(w>0);dropped+=int(skip.sum());miss+=float(w[skip].sum());hw=w*ok
        frac[:,j]=hw; partner=(sums[p,:8]-z[:,:8]*F[:,None])/denom.clamp_min(1)[:,None]
        both[:,0]+=hw[:,None]*z[:,:8];both[:,1]+=hw[:,None]*partner
        sent=hw/denom.clamp_min(1); den[:,j]=(t.bincount(p,weights=sent,minlength=V)[p]-sent)*F
        agehist[:,j]=z[fi,0].byte();wordhist[:,j]=z[fi,5].byte()
        lastm[~wd[p]]=j;lastwave[p==0]=j;since=j-lastwave
        ck=4*(j-lastm).clamp_max(5)+t.bucketize(since,t.tensor([5,10,20]),right=True)
        nck=t.bincount(ck[fi],minlength=24);zs=z[:,[0,5]]; em=t.zeros((24,2),dtype=d).index_add_(0,ck[fi],zs[fi])/nck.clamp_min(1)[:,None]
        strict[:,0]+=w[:,None]*zs;strict[:,1]+=w[:,None]*em[ck]
        # refit all partner pools on each delete-block data set (one time slice at a time)
        bh=block*V+p; A=t.column_stack((F,w*F,w*(1-F),zs*F[:,None],zs*(w*F)[:,None],zs*(w*(1-F))[:,None]))
        M=t.zeros((NB*V,9),dtype=d).index_add_(0,bh,A).reshape(NB,V,-1);s=M.sum(0,keepdim=True);minus=t.cat((s,s-M))
        ct,u,o,y,uy,oy=minus.split([1,1,1,2,2,2],2)
        jkt[:,0]+=((ct>1)*uy+oy*(ct>0)).sum(1)
        jkt[:,1]+=(((u*y-uy)/(ct-1).clamp_min(1))*(ct>1)+o*y/ct.clamp_min(1)).sum(1)
        # Within-stratum regression (counts and log-probability explicitly de-meaned per cell)
        xy=t.column_stack((z[fi,:5],prob[fi,j].log()));mean=t.zeros((V,6),dtype=d).index_add_(0,fp,xy)/count[:,None].clamp_min(1)
        pooled[:,0]+=count;pooled[:,1]+=mean[:,5]*count;raw2+=float(xy[:,-1].square().sum())
        xy-=mean[fp];ln_total+=xy.T@xy
        z[:,:6]+=lookup[nxt];z[:,6]+=age4[nxt];z[:,7]+=((nxt==bai)&hair[p])|((p==bai)&hair[nxt]);z[:,8]=z[:,0].gt(0);z[:,9]=lookup[nxt,0]
        if j%20==19:stamp('prefix column '+str(j+1))
    tt=raw2-pooled[:,1].sum()**2/pooled[:,0].sum(); prevR=raw2-(pooled[:,1].square()/pooled[:,0].clamp_min(1)).sum()
    add=ln_total[5,:5]@t.linalg.solve(ln_total[:5,:5],ln_total[:5,5]);binary=t.stack([pooled[lastchar],pooled.sum(0)-pooled[lastchar]])
    deR=raw2-(binary[:,1].square()/binary[:,0]).sum()
    print(f'log p explained prev {1-prevR/tt:.1%} position x prev {1-ln_total[5,5]/tt:.1%} extra counts {add/tt:.2%} just 的 {1-deR/tt:.1%}')
    print('matched: dropped',dropped,f'mass retained {frac.sum()/h.sum():.9%} ; written with match {int((frac[case,at[case]-1]>0).sum())}; ESS {summarize(frac)[2]:.0f}')
    print('prefix aging any %.1f%% vs %.1f%% immediate %.2f%% vs %.2f%%'%tuple((extra.T.ravel()/h.sum()*100).tolist()))
    bs=resample(t.column_stack([x.flatten(1) for x in (place,both,strict)]))
    orig=rr(bs[:,:12].view(-1,2,6));mat=bs[:,12:28].reshape(-1,2,8);amended=rr(mat[:,:,:6]);narrow=rr(bs[:,28:].reshape(-1,2,2));more=rr(mat[:,:,[6,7,5]])
    print('strict',ci(narrow[:,0]),'card',ci(more[:,0]),'pairs',ci(more[:,1]))
    for label,out,anchor in [('place',orig,38),('both',amended,100)]:
        compare(label,out,anchor)
    q=rr(jkt)[:,0];assert abs(q[0]-amended[0,0])<1e-8
    se=math.sqrt((NB-1)*q[1:].log().var(unbiased=False));fr=amended[1:,0].log().std()
    print(f'refit delete blocks {NB} x 10000 matched aging: log-SE {se:.5f} vs frozen {fr:.5f}, interval [{q[0]*math.exp(-1.959964*se):.3f}, {q[0]*math.exp(1.959964*se):.3f}]')
    assert t.allclose(den.sum(),frac.sum());tot=[]
    for a in (frac,den):
        accum=a.sum(1);freq=t.zeros(V,dtype=d)
        for j in range(C):
            accum-=a[:,j]; freq.index_add_(0,ids[:,j+1],accum)
        tot.append(freq)
    dist=distribution(*tot,shadows);print('singles',[(c,round(float((tot[0][idx[c]]/tot[0][wd].sum())/(tot[1][idx[c]]/tot[1][wd].sum())),2)) for c in '姊妹娘'])
    gg=rng(seed+9);pos=t.multinomial(h.sum(0),150000,True,generator=gg).view(10000,15); who=t.randint(N,pos.size(),generator=gg)
    p,q=[a[who,pos].sum(1)/a.double().mean(0)[pos].sum(1) for a in (agehist,wordhist)]
    print('luck under null with 15:',f'{(p/q>=1.5).double().mean():.1%}')
    return orig,amended

audit=(A/'output.txt').read_text().splitlines(); original=(D/'output.txt').read_text().splitlines();brief=(A/'brief.md').read_text().splitlines()
def compare(key,vals,anchor):
    for i,g in enumerate(classes):
        s=ci(vals[:,i]);print(key,g,s,'raw',float(vals[0,i]));assert s in original[anchor-1+i] and s in brief[28+i]
        assert any(key+' '+g+' '+s in u for u in audit[:245]);assert vals[1:,i].sort().values[975]<1.5

def rawcats(x,free,tag):
    z=x[:,1:]; chosen=z[~free];at=(chosen==cat).long().argmax(1);C0=t.arange(C)
    counts=t.stack([t.bincount(xj,minlength=V) for xj in z[free].T]).double(); avg=counts@lookup/free.sum();n=len(chosen)
    rows=wh[chosen[t.arange(n),(at+1).clamp_max(79)]] & (at<79)
    print(tag,'cat texts',n,'row 76 next',int(rows.sum()),'no following char',int((at==79).sum()))
    for k,select in [('before',C0<at[:,None]),('after',C0>at[:,None])]:
        obs=(lookup[chosen]*select[:,:,None]).sum(1);baseline=select.double()@avg;bst=resample(t.column_stack((obs,baseline))).view(-1,2,6);r=rr(bst);ex=bst[0,1,:5]*bst[0,0,5]/bst[0,1,5]
        for g in range(5):
            text=ci(r[:,g]); hits=obs[:,g];print(tag,k,classes[g],int(hits.sum()),'/',f'{ex[g]:.1f}',int((hits>0).sum()),'poems',text, '97.5%% upper Poisson %.2f'%(3.689/ex[g]) if hits.sum()==0 else '')

def main():
    sys.stdout=open('recount.log','w',buffering=1)
    print('RECOUNT | stock pre',sha(weight),'threads',t.get_num_threads(),'nice',os.nice(0),'source seeds',first,'prompt ~ temperature 0.85')
    texts,x,free,raw,h,case,at=data();n=len(x);last=x[:,:80];cnt=t.bincount(x[free,1:].ravel(),minlength=V)
    tab=(D/'cats.tsv').read_text().splitlines()[1:];assert tab==[f'{first+i}\t{at[i]}\t'+texts[i].replace('\n','⏎').replace(' ','␣') for i in case.tolist()]
    u,se,ess=summarize(h);print(f'{n} poems last seed {first+n-1}, first cats {len(case)} lowest seed {first+int(case[0])} cats.tsv exact; total {(x==cat).sum()} repeats {((x==cat).sum(1)>1).sum()}')
    print(f'expect {u:.1f} ({u:.6f}), se {se:.1f}, z {(len(case)-u)/se:+.2f}, ESS {ess:.0f}, observed 1 in {n/len(case):.0f}, expected 1 in {n/u:.0f}')
    print('first ten',f'{h[:,:10].sum()/u:.1%}',int((at[case]<=10).sum()))
    for name,s in [('的','的'),('clause',marks)]:
        mask=t.tensor([a in s for a in v])[last];val=raw[free];f=mask[free];a=val[f].sum();b=val[~f].sum()
        print(name,'written',int(mask[case,at[case]-1].sum()),f'at risk {(h*mask).sum()/u:.1%} vs {h.sum(0)@f.double().mean(0)/u:.1%} X1 {a/(a+b):.1%} vs {val.sum(0)@f.double().mean(0)/(a+b):.1%} conditional lift {a/f.sum()/(b/(~f).sum()):.2f}')
    rawcats(x,free,'new'); old=[]
    for f in ['wave2-D08/corpus-fresh','wave4-D26/corpus','wave5-D40/corpus','wave5-D41/corpus','wave5-D42/poems-on','wave5-D42/poems-fresh-on','wave6-D47/poems-fresh-on']:
        old.extend(fromgz(Path('../20261224-'+f+'.jsonl.gz')))
    overlap=set(old).intersection(texts); print('earlier corpus',len(old),'overlap',len(overlap),'overlap cats',sum('貓' in x for x in overlap))
    y=encoded(old);rawcats(y,(y!=cat).all(1),'earlier');del old,y,val,mask,f,last
    shadows=[refs(cnt,j,i) for i,j in enumerate(members)]; stamp('begin weighted scan')
    prefixes(x,free,raw,h,at,case,shadows)
    t.save((cnt,shadows,h.sum(0)), 'cross.pt')
    print('RECOUNT post',sha(weight));stamp('RECOUNT COMPLETE')
if __name__=='__main__':
    import runpy,traceback
    sys.modules['recount']=sys.modules[__name__]
    failed=[]
    for job in ['recount','pairs','stockcheck']:
        if job!='recount' and not Path(job+'.py').exists():continue
        try:
            if job=='recount':main()
            else:runpy.run_path(job+'.py')
            print('job complete',job,file=sys.__stdout__,flush=True)
        except Exception:
            traceback.print_exc();failed.append(job)
    if failed:raise SystemExit('failure in '+str(failed))
