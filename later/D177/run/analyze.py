"""D177 stage 2: stock, single-occurrence donors, paired transfers and predecessor intervention.
Run with 20261227/dpy analyze.py after sample.py, followed by stats.py. All outputs local.
"""
import sys
sys.dont_write_bytecode=True
from sample import t, check, model, texts, stamp, sha, START, FIT, TEST, OLD, D107, TABLE
import re, copy, itertools, random, dataclasses, gzip, traceback, contextlib
from pathlib import Path
from collections import defaultdict,Counter
import measures
K=6

@dataclasses.dataclass(frozen=True,slots=True)
class Pg:
    seed:int
    ids:tuple
    q:int
    han:tuple
    def key(self,k):
        return (self.han[k]-self.q,self.ids[self.q+1:self.han[0]],self.ids[self.q])
    def strict(self,k):
        if k<0: k+=len(self.han)
        return self.key(k)+(self.ids[self.han[k]-1],self.ids[self.han[k-1] if k else self.q])

def parse(m,strings,seed,tag):
    eligible=[]; miss=single=0
    for j,s in enumerate(strings):
        assert 1<len(s)<=81 and s.startswith('~') and '＊' not in s
        prev=None
        for block in re.finditer(r'[^~。？！\n]*[~。？！\n]',s):
            seq=tuple(block.start()+k for k,x in enumerate(block[0]) if '\u4e00'<=x<='\u9fff')
            if seq:
                if prev is not None:
                    assert block.end()==len(s)
                    if len(seq)==1: single+=1
                    else: eligible.append(Pg(seed+j,tuple(m.encode(s)),prev,seq))
                    break
                prev=seq[-1]
            if block[0][-1]=='~': prev=None
        else:
            assert len(s)==81; miss+=1
    print(tag,'seeds',seed,'to',seed+len(strings)-1,'n',len(strings),'missing',miss,'single',single,'eligible',len(eligible))
    assert len(eligible)+single+miss==len(strings)
    return eligible

def matches(p):
    # No probability information involved. Randomize both role and order once.
    order=list(range(len(p))); random.Random(17703).shuffle(order); h=len(order)//2
    a,b=order[:h],order[h:]; cand=defaultdict(list); strict=defaultdict(int)
    for j in b:
        cand[p[j].key(-2)].append(j)
        for k in range(len(p[j].han)-1):
            key=p[j].strict(k); strict[key]=max(strict[key],len(p[j].han))
    available=set(cand); pairs=[]; flags=t.zeros(len(p),4,dtype=t.long) # E, matched E, no support E, no strict support E
    for i in a:
        key=p[i].key(-1); flags[i,0]=1
        flags[i,3]=int(strict.get(p[i].strict(-1),0)<=len(p[i].han))
        if key not in available: flags[i,2]=1
        elif cand[key]:
            j=cand[key].pop(); pairs.append((i,j)); flags[i,1]=1
            assert p[j].key(-2)==key and p[i].seed!=p[j].seed
    assert len({p[r].seed for ij in pairs for r in ij})==2*len(pairs)
    n=len(pairs); print('match RNG 17703: E candidates',h,'P candidates',len(b),'pairs',n,'retained E',f'{n/h:.2%}','unmatched E',h-n,'no support',int(flags[:,2].sum()),'exhaustion',h-n-int(flags[:,2].sum()),'no strict longer interior',int(flags[:,3].sum()))
    print('matched keys',len({p[i].key(-1) for i,j in pairs}),'lags',sorted(Counter(p[i].key(-1)[0] for i,j in pairs).items()))
    print('matched same previous token',sum(p[i].ids[p[i].han[-1]-1]==p[j].ids[p[j].han[-2]-1] for i,j in pairs),'same prefix',sum(p[i].ids[:p[i].han[-1]]==p[j].ids[:p[j].han[-2]] for i,j in pairs))
    return pairs,flags

def donors(pages,pool,lab,n,seed):
    g=random.Random(seed); out=[]; labels=lab.tolist()
    for pg in pages:
        q=labels[pg.ids[pg.q]]; assert q>=0; row=[]
        for u in range(n):
            a=g.choice(pool)
            while labels[a]==q: a=g.choice(pool)
            b=g.choice(pool)
            while labels[b] in (q,labels[a]): b=g.choice(pool)
            row.append((a,b))
        out.append(row)
    return t.tensor(out)

class Replace:
    def __init__(self,ids,embed): self.ids=ids; self.embed=embed
    def __getitem__(self,k):
        assert k is self.ids
        return self.embed

def norm(x): return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()

def batch(pages,ts):
    # ts may have several requested targets per poem. Cut at the last one; earlier
    # predictions protected by causal mask. t = target index, output at t-1.
    ids=t.zeros(len(pages),max(max(u) for u in ts),dtype=t.long)
    rows=[]; read=[]
    for r,(pg,us) in enumerate(zip(pages,ts,strict=True)):
        e=max(us); ids[r,:e]=t.tensor(pg.ids[:e]); rows.extend([r]*len(us)); read.extend(u-1 for u in us)
    return ids,t.tensor([pg.q for pg in pages]),t.tensor(rows),t.tensor(read)

class Probe:
    def __init__(self,m,lab):
        self.m=m; self.lab=lab; w=m.W
        self.partners=((lab[:,None]==lab[None,:]) & (lab[:,None]>=0)).fill_diagonal_(False).double()
        self.snd=(w['input.meaning'][:,96:115] @ w['descriptors'][96:115]).T.contiguous()
        self.n=0; self.recon=0.; self.identity=0.; self.prerr=0.; self.crossed=0
    def score(self,ids,cue,rows,pos,panel):
        m=self.m; w=m.W; r=t.arange(len(ids)); orig=ids[r,cue]; n,k,_=panel.shape
        assert n==len(ids) and bool((pos>cue[rows]).all()) and bool((self.lab[orig][:,None,None]!=self.lab[panel]).all()) and bool((self.lab[panel[:,:,0]]!=self.lab[panel[:,:,1]]).all())
        # Arm zero is the native reference for each change. Addition at one occurrence only.
        donor=t.cat((orig[:,None],panel.flatten(1)),1); count=1+2*k
        x=m.embed[ids].repeat_interleave(count,0); a=t.arange(n*count); c=cue.repeat_interleave(count)
        x[a,c]+=self.snd[donor.flatten()]-self.snd[orig.repeat_interleave(count)]
        for layer in range(2):
            h=norm(x); add=0; name='layers.'+str(layer)
            for j in range(2):
                head=name+'.heads.'+str(j)
                att=m._scores(h,head,j).softmax(-1)
                add=add+att @ (h @ w[head+'.v'].T) @ w[head+'.o'].T
            x=x+add; x=x+(norm(x) @ w[name+'.first'].T).relu() @ w[name+'.second'].T
        # Only selected readout rows are needed. Future copy slots have score -inf.
        h=norm(x); ptr=m._scores(h,'pointer',2)
        take=rows[:,None]*count+t.arange(count)[None,:]
        v=h[take,pos[:,None]] @ m.unembed.T + w['bias'][pos,None,:]
        u=ptr[take,pos[:,None]]; labels=ids[rows,None,:].expand_as(u)
        assert (u.exp()*(t.arange(ids.shape[1])[None,None,:]>pos[:,None,None])).count_nonzero()==0
        # Both routes compete on a single scale. Copy mass on every instance of
        # a character is aligned by label before any subtraction of log scores.
        logz=v.exp().scatter_add(2,labels,u.exp()).log()
        b=logz[:,0]; ds=logz[:,1:].view(-1,k,2,384)-b[:,None,None,:]
        # Independent reconstruction via stock's joint softmax then scatter.
        joint=t.cat((v,u),2).softmax(2)
        direct=joint[:,:,:384].scatter_add(2,labels,joint[:,:,384:])
        check0=(b.softmax(-1)-direct[:,0]).abs().max()
        checkd=((b[:,None,None,:]+ds).softmax(-1)-direct[:,1:].view_as(ds)).abs().max()
        err=float(t.maximum(check0,checkd)); assert err<1e-10 and t.isfinite(logz).all()
        self.n+=direct.shape[0]*count; self.recon=max(self.recon,err)
        return b,ds,direct
    def verify(self,pages,panel):
        # Native and donor: direct stock forward on unpadded truncated prefix,
        # rebuilding descriptor projection rather than applying an additive delta.
        worst=0.; tests=0; repeats=0
        for i,p in enumerate(pages):
            ids,cue,rows,pos=batch([p],[p.han[-2:]])
            multi=int((ids==ids[0,p.q]).sum())>1
            if tests>=12 and not multi: continue
            repeats+=int(multi); pairs=panel[i:i+1]; b,ds,ref=self.score(ids,cue,rows,pos,pairs)
            for slot,k in enumerate(p.han[-2:]):
                tmp=ids[:,:k]; old=p.ids[p.q]; w=self.m.W
                for arm,d in enumerate((old,*pairs.flatten().tolist())):
                    if arm:
                        features=w['descriptors'][:,old].clone(); features[96:115]=w['descriptors'][96:115,d]
                        x=self.m.embed[tmp]; x[0,p.q]=w['input.meaning'] @ features + w['input.word'][:,old]
                        alt=copy.copy(self.m); alt.embed=Replace(tmp,x)
                    else: alt=self.m
                    expected=alt.forward(tmp).exp()[0,-1]
                    worst=max(worst,float((expected-ref[slot,arm]).abs().max()))
            tests+=1
            if tests>=12 and repeats>=4: break
        print('GATE truncated stock + rebuilt single-occurrence donors vs custom n-pages',tests,'including repeated cue',repeats,'max_abs',worst)
        assert worst<1e-10 and repeats>=4
    def mass(self,p,masks):
        # p and masks: [slot,draw,arm,c]. Pool draws, never separate them for inference.
        assert p.shape==masks.shape
        return t.stack(((p*masks).sum((2,3)),(p*masks.flip(2)).sum((2,3))),2).mean(1)
    def ordinary(self,pages,panel,tag,flags=None):
        test=flags is not None; assert panel.shape==(len(pages),1,2)
        ts=[p.han[-2:][::-1] if test else p.han[:-1] for p in pages]
        counts=t.tensor([len(x) for x in ts]); off=counts.cumsum(0)-counts
        n=len(pages); data=t.full((int(counts.sum()),4),t.nan)
        order=sorted(range(n),key=lambda j:max(ts[j])); step=72
        for s in range(0,n,step):
            js=order[s:s+step]; same=panel[js]
            ids,cue,rows,pos=batch([pages[j] for j in js],[ts[j] for j in js])
            b,ds,prob=self.score(ids,cue,rows,pos,same)
            out=self.mass(prob[:,1:,None,:].transpose(1,2),self.partners[same[rows]])
            dst=t.cat([t.arange(off[j],off[j]+len(ts[j])) for j in js])
            data[dst,:2]=out; data[dst,2]=prob[:,0].amax(-1); data[dst,3]=.5*(prob[:,1]-prob[:,2]).abs().sum(-1)
            if s and s%7200==0: stamp(tag,'pages',s)
        assert t.isfinite(data).all() and (data>=0).all()
        path=Path(tag+'.tsv.gz'); idx=0; pairs=panel[:,0].tolist(); vals=data.tolist()
        with gzip.open(path,'wt',compresslevel=3) as f:
            print('page seed cue target lag prev cue_id A B M X peak TV roleE selectedE unsupportedE noStrictE'.replace(' ','\t'),file=f)
            for j,p in enumerate(pages):
                fl=flags[j].tolist() if test else [0]*4
                for k in ts[j]:
                    assert k in p.han and (test or k!=p.han[-1])
                    print(j,p.seed,p.q,k,k-p.q,p.ids[k-1],p.ids[p.q],*pairs[j],*vals[idx],*fl,sep='\t',file=f); idx+=1
        assert idx==len(data)
        print('saved',path,'sha256',sha(path),'slots',idx,'TV',f'{float(data[:,3].mean()):.9f}','positive',int((data[:,3]>1e-12).sum()))
        return data
    def cross(self,pages,pairs,draws,ev):
        # cube[block,shape,ranking,change,M/X]; shape==ranking selects an actual baseline.
        n=len(pairs); cube=t.full((n,2,2,2,2),t.nan); swap=t.zeros(n,2,2,2); meta=t.zeros(n,6)
        order=sorted(range(n),key=lambda u:max(pages[pairs[u][0]].han[-1],pages[pairs[u][1]].han[-2]))
        ctrl=0; step=12
        for s in range(0,n,step):
            js=order[s:s+step]; m=len(js); rows=[j for w in js for j in pairs[w]]
            pgs=[pages[j] for j in rows]; ts=[(p.han[-1-r%2],) for r,p in enumerate(pgs)]
            ids,cue,r,pos=batch(pgs,ts); panel=draws[js].repeat_interleave(2,0)
            assert t.equal(panel[::2],panel[1::2]); mask=self.partners[draws[js]]
            b,ds,ref=self.score(ids,cue,r,pos,panel)
            peaks=ref[:,0].amax(-1).view(m,2); assert (peaks-ev.view(-1,2,4)[rows,t.arange(2*m)%2,2].view(m,2)).abs().max()<1e-10
            prev=ids[r,pos].view(m,2); diff=(prev[:,0]!=prev[:,1]) & (self.lab[prev]>=0).all(1)
            tv=.5*(ref[:,1::2]-ref[:,2::2]).abs().sum(-1).mean(1).view(m,2)
            meta[js]=t.cat((peaks,prev.double(),tv),1)
            b=b.view(m,2,384); ds=ds.view(m,2,K,2,384); direct=ref[:,1:].reshape_as(ds)
            # sorted mass profiles, inverse permutations by character id
            shape,order_id=t.sort(b,dim=-1,descending=True,stable=True)
            rank=order_id.argsort(-1)
            for i,j in itertools.product(range(2),repeat=2):
                base=shape[:,i].gather(1,rank[:,j]); assert i!=j or t.equal(base,b[:,i])
                for k in range(2):
                    out=(base[:,None,None,:]+ds[:,k]).softmax(-1)
                    cube[js,i,j,k]=self.mass(out,mask)
                    if i==j==k:
                        err=float((out-direct[:,i]).abs().max()); self.identity=max(err,self.identity); assert err<1e-10
                        self.crossed+=m*K*2
            if not ctrl:
                # Negative controls by collapsing one source. Inject a 0.25 log-unit
                # advantage in one source on the corresponding classmates only.
                def control(base,change):
                    cells=t.stack([self.mass((base[:,i,None,None,:]+change[:,j]).softmax(-1),mask).sum(0) for i,j in itertools.product(range(2),repeat=2)]).view(2,2,2)
                    a,c,d,e=(cells[:,:,0]/cells[:,:,1]).log().flatten().tolist()
                    return .5*((a-d)+(c-e)),.5*((a-c)+(d-e))
                shared=b[:,0:1].expand_as(b); same=ds[:,0:1].expand_as(ds)
                bz,sv=control(shared,ds); bv,sz=control(b,same)
                z=t.zeros_like(ds); z[:,0]=.25*mask
                bp,sp=control(shared,z)
                print('GATE collapsed baseline B',bz,'S',sv,'collapsed change B',bv,'S',sz,'planted 0.25 B',bp,'S',sp)
                assert max(abs(bz),abs(sz),abs(bp))<1e-12 and sp>0; ctrl=1
            # Edited pages: change *just* the last visible Han and its copy label.
            # All scoring positions are the very last actual token in each row.
            at=diff.nonzero().flatten()
            if len(at):
                take=(2*at[:,None]+t.arange(2)[None,:]).flatten(); rr=t.arange(len(take))
                edit=ids[take].clone(); edit[rr,pos[take]]=prev[at].flip(1).flatten()
                assert ((edit!=ids[take]).sum(1)==1).all()
                eb,ed,ep=self.score(edit,cue[take],rr,pos[take],panel[take])
                ed=ed.view(len(at),2,K,2,384)
                ii=t.tensor(js)[at]
                for i,j in itertools.product(range(2),repeat=2):
                    out=(b[at,i,None,None,:]+ed[:,j]).softmax(-1)
                    swap[ii,i,j]=self.mass(out,mask[at])
            if s and s%1200==0: stamp('crossed pairs',s,'of',n)
        assert t.isfinite(cube).all() and (cube>=0).all() and t.isfinite(swap).all() and (swap>=0).all()
        path=Path('pairs.tsv.gz')
        with gzip.open(path,'wt',compresslevel=3) as f:
            head=['E','P','seedE','seedP','posE','posP','lag','cue','peakE','peakP','prevE','prevP','tvE','tvP']
            head+=[f'{arm}{i}' for i in range(K) for arm in 'AB']+[f'{v}{i}{j}{k}' for i,j,k in itertools.product(range(2),repeat=3) for v in 'MX']+[f'edit{v}{i}{k}' for i,k in itertools.product(range(2),repeat=2) for v in 'MX']
            print(*head,sep='\t',file=f)
            for w,(i,j) in enumerate(pairs):
                e,p=pages[i],pages[j]; key=e.key(-1); assert key==p.key(-2)
                row=[i,j,e.seed,p.seed,e.han[-1],p.han[-2],key[0],key[2],*meta[w].tolist(),*draws[w].flatten().tolist(),*cube[w].flatten().tolist(),*swap[w].flatten().tolist()]
                assert len(row)==len(head); print(*row,sep='\t',file=f)
        print('saved',path,'sha256',sha(path),'pairs',n,'edited pairs',int((swap.sum((1,2,3))>0).sum()),'edit cells zero if ineligible')
        print('GATE all diagonal reconstructions vs direct softmax/scatter matched arms',self.crossed,'max abs',self.identity,'all native/donor/edited slot-arms',self.n,'max abs',self.recon)
        print('matched raw mean TV E P',*[f'{x:.9f}' for x in meta[:,4:].mean(0)])
        assert self.crossed==n*2*K*2 and meta[:,4:].mean()>1e-8

def main():
    gen=Path('generate.log').read_text(); assert 'GENERATION PASS' in gen and sha('prefixes.txt.gz') in gen and sha('sample.py') in gen
    check('pre-analysis'); print('analyze.py sha256',sha('analyze.py')); m=model()
    lab=measures.pronunciations(m,TABLE)[4]; pr=Probe(m,lab)
    cnt=measures.extract(m,texts(OLD/'fresh.txt.gz'))[0]; pool=[u for u,n in cnt.items() if n>=5]
    print('D15-repl frozen donors count>=5',len(pool),'input sound rows 96–114; raw probability over 384 labels, no temperature or mask')
    assert len(pool)==342 and all(lab[i]>=0 for i in pool)
    strings=texts('prefixes.txt.gz'); assert len(strings)==FIT+TEST
    fit=parse(m,strings[:FIT],START,'fit'); test=parse(m,strings[FIT:],START+FIT,'test')
    assert len({p.seed for p in fit+test})==len(fit)+len(test) and START>1071272056 and START>151234600
    print('GATE distinct streams from D107, D15-repl and each other; shared strings not excluded')
    pairs,flags=matches(test)
    df=donors(fit,pool,lab,1,17701); de=donors(test,pool,lab,1,17702); dp=donors([test[i] for i,j in pairs],pool,lab,K,17704)
    print('donor RNGs 17701 fit, 17702 test, 17704 matched and edited pairs; panel size',K)
    pr.verify(fit,df)
    stamp('fit nonfinal slots'); pr.ordinary(fit,df,'fit')
    stamp('test final then penultimate'); ev=pr.ordinary(test,de,'test',flags)
    stamp('matched E/P and predecessor exchange'); pr.cross(test,pairs,dp,ev)
    assert sha('analyze.py') in Path('measure.log').read_text(); check('post-analysis'); stamp('MEASURE PASS')
if __name__=='__main__':
    with open('measure.log','w',buffering=1) as log, contextlib.redirect_stdout(log):
        try: main()
        except BaseException: traceback.print_exc(file=log); raise
